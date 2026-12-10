"""The decoder's residual units as tensor-core kernels (mtsidon_fast.units) against cuDNN convolutions with
Snake kernels: time and error per block, the configurations the kernels chose, and whole decodes.

    python tools/probe_units.py --out outputs/units [--rows 4 --frames 766]
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from mtsidon_fast import fused as F
from mtsidon_fast import units as U
from mtsidon_fast.checkpoint import read_config, read_state, resolve
from mtsidon_fast.flops import decoder_per_frame
from mtsidon_fast.modules import Decoder, fold_weight_norm


def timed(fn, repeat: int = 5) -> float:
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
    report = {"gpu": torch.cuda.get_device_name(), "rows": args.rows, "frames": args.frames, "per_frame": per_frame,
              "blocks": [], "decodes": {}}
    print("multiply-adds per latent frame:", per_frame)

    with torch.no_grad():
        exact = F.FusedDecoder(module, torch.float32)
        decoders = {"cudnn": F.FusedDecoder(module, torch.float16)}
        for mode in U.MODES:
            try:
                units = ("cudnn", "cudnn", mode, mode) if mode == "rows" else mode  # rows: narrow blocks only
                decoders[mode] = F.FusedDecoder(module, torch.float16, units=units)
            except Exception as error:  # noqa: BLE001 - a kernel that does not compile is a result too
                print(f"mode {mode} failed: {type(error).__name__}: {str(error)[:2000]}", flush=True)
        for kernel in (U._conv_snake, U._conv_rows, U._mix_add):
            print("configurations:", kernel.fn.__name__ if hasattr(kernel, "fn") else kernel,
                  {str(k): str(v) for k, v in kernel.cache.items()}, flush=True)
        rate = 1
        for index, up in enumerate(exact.ups):
            rate *= up.stride[1]
            channels, length = up.out_channels, args.frames * rate
            x = (torch.randn(args.rows, channels, 1, length, device="cuda") * 0.3).contiguous(
                memory_format=torch.channels_last)
            reference = exact._block(index, x.clone())
            half = x.half()
            copy = timed(lambda: half.clone())
            macs = sum(c.weight.numel() + m.weight.numel() for c, m in zip(
                decoders["cudnn"].convs[3 * index:3 * index + 3], decoders["cudnn"].mixes[3 * index:3 * index + 3]))
            entry = {"channels": channels, "length": length, "copy_ms": copy, "modes": {}}
            for mode, decoder in decoders.items():
                if decoder.modes[index] != mode:
                    continue
                ms = timed(lambda: decoder._block(index, half.clone())) - copy
                entry["modes"][mode] = {"ms": ms, "snr_db": snr(decoder._block(index, half.clone()).float(), reference),
                                        "tflops": 2 * macs * args.rows * length / ms / 1e9}
                if mode != "cudnn":
                    unit = decoder.kernels[index][0]
                    u, h = half.clone(), torch.empty_like(half)
                    if mode != "hybrid":
                        entry["modes"][mode]["conv_ms"] = timed(lambda: unit.conv(u, h))
                    entry["modes"][mode]["mix_ms"] = timed(
                        lambda: unit.mix(u, half, torch.empty_like(half), h, mode == "hybrid"))
            report["blocks"].append(entry)
            print(f"block {index} ({channels} channels, {args.rows} x {length}):", json.dumps(entry), flush=True)
            del x, half, reference

        print("choices:", json.dumps(decoders["cudnn"].choices, indent=1))
        mixed = {"cudnn": decoders["cudnn"], "hybrid": decoders.get("hybrid"), "kernel": decoders.get("kernel"),
                 "rows": decoders.get("rows")}
        for units in (("cudnn", "hybrid", "hybrid", "hybrid"), ("cudnn", "cudnn", "hybrid", "hybrid"),
                      ("hybrid", "hybrid", "rows", "rows"), ("cudnn", "hybrid", "hybrid", "rows")):
            try:
                mixed["+".join(units)] = F.FusedDecoder(module, torch.float16, units=units)
            except Exception as error:  # noqa: BLE001
                print(f"units {units} failed: {type(error).__name__}: {str(error)[:300]}", flush=True)
        for rows, frames in ((1, 150), (1, 500), (1, 782), (args.rows, args.frames), (8, 782), (4, 1532), (2, 3032)):
            z = torch.randn(rows, module.model[0].in_channels, frames, device="cuda")
            reference = module(z)
            entry = {}
            for name, decoder in mixed.items():
                if decoder is None:
                    continue
                ms = timed(lambda: decoder(z))
                entry[name] = {"ms": ms, "snr_db": snr(decoder(z).float(), reference),
                               "mfu_989": 2 * per_frame * rows * frames / ms / 989e9}
            report["decodes"][f"{rows}x{frames}"] = entry
            print(f"{rows}x{frames}:", json.dumps(entry), flush=True)
            del z, reference
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_units.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
