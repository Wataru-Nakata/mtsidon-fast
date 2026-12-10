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
        kernel = F.FusedDecoder(module, torch.float16, units="kernel")
        plain = F.FusedDecoder(module, torch.float16, units="cudnn")
        exact = F.FusedDecoder(module, torch.float32)
        print("configurations:", {str(k): str(v) for k, v in {**U._conv_snake.cache, **U._mix_add.cache}.items()})
        rate = 1
        for index, up in enumerate(plain.ups):
            rate *= up.stride[1]
            channels, length = up.out_channels, args.frames * rate
            x = (torch.randn(args.rows, channels, 1, length, device="cuda") * 0.3).contiguous(
                memory_format=torch.channels_last)
            reference = exact._units(index, x.clone())
            half = x.half()
            outputs = {"cudnn": plain._units(index, half.clone()), "kernels": kernel._units_fused(index, half.clone())}
            copy = timed(lambda: half.clone())
            entry = {"channels": channels, "length": length, "copy_ms": copy,
                     "cudnn_ms": timed(lambda: plain._units(index, half.clone())) - copy,
                     "kernels_ms": timed(lambda: kernel._units_fused(index, half.clone())) - copy,
                     "snr_db": {k: snr(v.float(), reference) for k, v in outputs.items()}}
            macs = sum(u.w.numel() + u.m.numel() for u in kernel.kernels[index]) * args.rows * length
            entry["tflops"] = {k: 2 * macs / entry[f"{k}_ms"] / 1e9 for k in ("cudnn", "kernels")}
            u = kernel._snake(half.clone(), plain.plan[index][1][0][0], torch.empty_like(half))
            h = torch.empty_like(half)
            unit = kernel.kernels[index][0]
            entry["conv_snake_ms"] = timed(lambda: unit.conv(u, h))
            entry["mix_add_ms"] = timed(lambda: unit.mix(h, half, torch.empty_like(half), torch.empty_like(half)))
            report["blocks"].append(entry)
            print(f"block {index} ({channels} channels, {args.rows} x {length}):", json.dumps(entry), flush=True)
            del x, half, reference, outputs, u, h

        auto = F.FusedDecoder(module, torch.float16)
        print("choices:", json.dumps(auto.choices, indent=1))
        report["choices"] = auto.choices
        for rows, frames in ((1, 150), (1, 500), (1, 782), (args.rows, args.frames), (8, 782)):
            z = torch.randn(rows, module.model[0].in_channels, frames, device="cuda")
            reference = module(z)
            entry = {}
            for name, decoder in (("cudnn", plain), ("kernels", kernel), ("auto", auto)):
                ms = timed(lambda: decoder(z))
                entry[name] = {"ms": ms, "snr_db": snr(decoder(z).float(), reference),
                               "mfu_989": 2 * per_frame * rows * frames / ms / 989e9}
            report["decodes"][f"{rows}x{frames}"] = entry
            print(f"{rows}x{frames}:", json.dumps(entry), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_units.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
