"""Three things that could still move the fast configuration, each measured on its own:

1. the fastest library attention of this environment on the conditioner's shape with no relative-position bias
   (the bound for a better attention kernel; the model's kernel also adds the bias),
2. the dilation-9 convolutions as TensorRT engines built at optimization level 3 and 5,
3. decoding longer pieces with engines (less repeated context, if the time per frame holds).

    python tools/probe_levers.py --out outputs/levers
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from mtsidon_fast import fused as F
from mtsidon_fast.checkpoint import read_config, read_state, resolve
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--peak", type=float, default=989e12)
    args = parser.parse_args()
    report = {"gpu": torch.cuda.get_device_name(), "attention": {}, "dilation9": [], "pieces": {}}
    args.out.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch, frames in ((4, 6000), (8, 1500)):
            q, k, v = (torch.randn(batch, 16, frames, 64, device="cuda").half() for _ in range(3))
            flops = 4 * batch * 16 * frames * frames * 64
            entry = {}
            for name, flags in (("flash", (True, False, False)), ("memory efficient", (False, False, True)),
                                ("math", (False, True, False))):
                try:
                    with torch.backends.cuda.sdp_kernel(enable_flash=flags[0], enable_math=flags[1],
                                                        enable_mem_efficient=flags[2]):
                        ms = timed(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v))
                    entry[name] = {"ms": ms, "tflops": flops / ms / 1e9, "share_of_peak": flops / ms * 1e3 / args.peak}
                except Exception as error:  # noqa: BLE001 - an unavailable kernel is a result
                    entry[name] = {"error": f"{type(error).__name__}: {str(error)[:300]}"}
            report["attention"][f"{batch}x{frames}"] = entry
            print(f"attention {batch}x{frames}:", json.dumps(entry), flush=True)
            del q, k, v

        directory = resolve(args.model)
        vae = read_config(directory)["vae"]
        module = Decoder(int(vae["latent_dim"]), int(vae["decoder_channels"]), vae.get("decoder_rates", (8, 5, 4, 3)))
        module.load_state_dict(fold_weight_norm(read_state(directory, "vae.decoder.")), strict=True)
        module = module.cuda().eval().requires_grad_(False)
        plain = F.FusedDecoder(module, torch.float16)
        rate = 1
        for index, up in enumerate(plain.ups):
            rate *= up.stride[1]
            conv = plain.convs[3 * index + 2]
            source = conv if isinstance(conv, torch.nn.Conv2d) else F._dilated(conv)
            n = 766 * rate
            x = (torch.randn(4, source.in_channels, 1, n, device="cuda") * 0.3).half().contiguous(
                memory_format=torch.channels_last)
            entry = {"channels": source.in_channels, "shape": list(x.shape), "cudnn_ms": timed(lambda: conv(x))}
            for level in (3, 5):
                try:
                    t0 = time.time()
                    engine = TrtConv(source, (1, 4, 8), (1, n, 782 * rate), opt_level=level)
                    entry[f"level{level}_build_s"] = time.time() - t0
                    entry[f"level{level}_ms"] = timed(lambda: engine(x))
                    del engine
                except Exception as error:  # noqa: BLE001
                    entry[f"level{level}_error"] = f"{type(error).__name__}: {str(error)[:300]}"
            report["dilation9"].append(entry)
            print("dilation 9:", json.dumps(entry), flush=True)
            del x
        del plain

        long = F.FusedDecoder(module, torch.float16, engines=(8, 3064), cache=args.out / "engines")
        for rows, frames in ((4, 766), (4, 782), (2, 1532), (1, 3064), (2, 3064), (8, 766)):
            z = torch.randn(rows, module.model[0].in_channels, frames, device="cuda")
            ms = timed(lambda: long(z), 5)
            report["pieces"][f"{rows}x{frames}"] = {"ms": ms, "us_per_frame": 1e3 * ms / rows / frames}
            print(f"pieces {rows}x{frames}: {ms:.2f} ms, {1e3 * ms / rows / frames:.2f} us a frame", flush=True)
    (args.out / "probe_levers.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
