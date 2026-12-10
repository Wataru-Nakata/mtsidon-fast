"""The decoder's convolutions as one-layer TensorRT engines (mtsidon_fast.trtconv) against cuDNN: each
convolution alone, the tensor formats TensorRT chose, and whole decodes with the units' kernels.

    python tools/probe_trtconv.py --out outputs/trtconv [--rows 4 --frames 766]
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from mtsidon_fast import fused as F
from mtsidon_fast.checkpoint import read_config, read_state, resolve
from mtsidon_fast.flops import decoder_per_frame
from mtsidon_fast.modules import Decoder, fold_weight_norm
from mtsidon_fast.trtconv import TrtConv


def timed(fn, repeat: int = 7) -> float:
    fn()
    best = float("inf")
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def snr(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float(10 * torch.log10(ref.double().pow(2).sum() / (x.double() - ref.double()).pow(2).sum().clamp_min(1e-30)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--frames", type=int, default=766)
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    directory = resolve(args.model)
    vae = read_config(directory)["vae"]
    module = Decoder(int(vae["latent_dim"]), int(vae["decoder_channels"]), vae.get("decoder_rates", (8, 5, 4, 3)))
    module.load_state_dict(fold_weight_norm(read_state(directory, "vae.decoder.")), strict=True)
    module = module.cuda().eval().requires_grad_(False)
    per_frame = decoder_per_frame(module)
    report = {"gpu": torch.cuda.get_device_name(), "rows": args.rows, "frames": args.frames, "ops": [], "decodes": {}}

    with torch.no_grad():
        plain = F.FusedDecoder(module, torch.float16)
        exact = F.FusedDecoder(module, torch.float32)
        rate, unit, shown = 1, 0, False
        for index, up in enumerate(plain.ups):
            ops = [("up", up, exact.ups[index], args.frames * rate)]
            rate *= up.stride[1]
            length = args.frames * rate
            for k in range(3):
                conv = plain.convs[unit + k]
                source = conv if isinstance(conv, torch.nn.Conv2d) else F._dilated(conv)
                ops.append((f"conv dilation {3 ** k}", source, exact.convs[unit + k], length))
                if not isinstance(conv, torch.nn.Conv2d):
                    ops.append((f"phased dilation {3 ** k}", conv, exact.convs[unit + k], length))
            ops.append(("mix", plain.mixes[unit], exact.mixes[unit], length))
            unit += 3
            for name, conv, reference, n in ops:
                x = (torch.randn(args.rows, conv.in_channels if hasattr(conv, "in_channels") else conv.conv.in_channels,
                                 1, n, device="cuda") * 0.3).contiguous(memory_format=torch.channels_last)
                half = x.half()
                want = reference(x)
                entry = {"block": index, "op": name, "shape": list(x.shape), "cudnn_ms": timed(lambda: conv(half)),
                         "cudnn_snr": snr(conv(half).float(), want)}
                if not name.startswith("phased"):
                    try:
                        t0 = time.time()
                        engine = TrtConv(conv, (1, args.rows, 8), (1, n, 4 * n))
                        entry.update(build_seconds=time.time() - t0, trt_ms=timed(lambda: engine(half)),
                                     trt_snr=snr(engine(half).float(), want))
                        out = engine(half)
                        engine.context.set_tensor_address("y", out.data_ptr())
                        entry["trt_ms_same_output"] = timed(lambda: engine.context.execute_async_v3(
                            torch.cuda.current_stream().cuda_stream))
                        if not shown and name.startswith("conv"):
                            print("engine:", engine.information()[:3000], flush=True)
                            shown = True
                        del engine
                    except Exception as error:  # noqa: BLE001 - a build failure is a result too
                        entry["trt_error"] = f"{type(error).__name__}: {str(error)[:600]}"
                report["ops"].append(entry)
                print(json.dumps(entry), flush=True)
                del x, half, want

        decoders = {"cudnn": plain}
        for name, options in (("hybrid", dict(units="hybrid")),
                              ("trt convolutions", dict(engines=(8, 3100))),
                              ("trt convolutions, hybrid", dict(units="hybrid", engines=(8, 3100))),
                              ("trt convolutions, hybrid below 768", dict(units=("cudnn", "hybrid", "hybrid", "hybrid"),
                                                                           engines=(8, 3100)))):
            try:
                t0 = time.time()
                decoders[name] = F.FusedDecoder(module, torch.float16, **options)
                print(f"built {name} in {time.time() - t0:.1f} s", flush=True)
            except Exception as error:  # noqa: BLE001 - a build failure is a result too
                print(f"{name} failed: {type(error).__name__}: {str(error)[:1500]}", flush=True)
        for rows, frames in ((1, 150), (1, 500), (1, 782), (args.rows, args.frames), (8, 782), (4, 1532), (2, 3032)):
            z = torch.randn(rows, module.model[0].in_channels, frames, device="cuda")
            reference = module(z)
            entry = {}
            for name, decoder in decoders.items():
                ms = timed(lambda: decoder(z), 5)
                entry[name] = {"ms": ms, "snr_db": snr(decoder(z).float(), reference),
                               "mfu_989": 2 * per_frame * rows * frames / ms / 989e9}
            report["decodes"][f"{rows}x{frames}"] = entry
            print(f"{rows}x{frames}:", json.dumps(entry), flush=True)
            del z, reference
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_trtconv.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
