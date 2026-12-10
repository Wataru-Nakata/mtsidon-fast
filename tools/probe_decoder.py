"""Where the fused decoder's time goes: every convolution and Snake of one decode, timed on its real input.

    python tools/probe_decoder.py --out <dir> [--rows 4 --frames 766]

For each convolution: channels last and channels first, float16 and float32, with and without cuDNN's benchmark,
and the forms mtsidon_fast.fused chooses between.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--frames", type=int, default=766)
    args = parser.parse_args()

    from mtsidon_fast import fused as F
    from mtsidon_fast.checkpoint import read_config, read_state, resolve
    from mtsidon_fast.modules import Decoder, fold_weight_norm

    directory = resolve(args.model)
    vae = read_config(directory)["vae"]
    module = Decoder(int(vae["latent_dim"]), int(vae["decoder_channels"]), vae.get("decoder_rates", (8, 5, 4, 3)))
    module.load_state_dict(fold_weight_norm(read_state(directory, "vae.decoder.")))
    module = module.cuda().eval().requires_grad_(False)
    z = torch.randn(args.rows, module.model[0].in_channels, args.frames, device="cuda")
    reference = module(z)
    candidate = F.FusedDecoder(module, torch.float16)
    print("choices:", json.dumps(candidate.choices, indent=1))
    error = float((candidate(z).float() - reference).abs().max())
    print(f"whole decode {timed(lambda: candidate(z)):.2f} ms, max error {error:.4f}", flush=True)
    for rows, frames in ((1, 150), (1, 500), (1, 782), (8, 782)):
        small = torch.randn(rows, module.model[0].in_channels, frames, device="cuda")
        print(f"   {rows}x{frames}: {timed(lambda: candidate(small)):.2f} ms", flush=True)
    decoder = F.FusedDecoder(module, torch.float16, calibrate=0)

    # record every convolution's and Snake's input during one decode
    records = []
    convs = [decoder.first, *decoder.ups, *decoder.convs, *decoder.mixes, decoder.last]
    names = {id(decoder.first): "first", id(decoder.last): "last"}
    names.update({id(m): f"up{i}" for i, m in enumerate(decoder.ups)})
    names.update({id(m): f"conv{i}" for i, m in enumerate(decoder.convs)})
    names.update({id(m): f"mix{i}" for i, m in enumerate(decoder.mixes)})
    hooks = [m.register_forward_pre_hook(lambda mod, inp: records.append((names[id(mod)], mod, inp[0].clone())))
             for m in convs]
    original = F.snake

    def recording(x, alpha, recip, out=None):
        records.append(("snake", (alpha, recip, out is not None), x.clone()))
        return original(x, alpha, recip, out)

    F.snake = recording
    decoder(z)
    F.snake = original
    for hook in hooks:
        hook.remove()
    whole = timed(lambda: decoder(z), repeat=2)
    print(f"whole decode {args.rows}x{args.frames}, nothing phased: {whole:.1f} ms", flush=True)

    report = {"whole_ms": whole, "ops": []}
    totals = {}
    for name, what, x in records:
        entry = {"op": name, "shape": list(x.shape)}
        if name == "snake":
            alpha, recip, out_of_place = what
            target = torch.empty_like(x)
            entry["fused_ms"] = timed(lambda: original(x, alpha, recip, target))
            a, r = alpha[None, :, None, None], recip[None, :, None, None]
            entry["torch_ms"] = timed(lambda: x + r.half() * torch.sin(a.half() * x).pow(2))
        else:
            for layout, fmt in (("last", torch.channels_last), ("first", torch.contiguous_format)):
                for dtype in (torch.float16, torch.float32):
                    conv = copy.deepcopy(what).to(dtype).to(memory_format=fmt)
                    inp = x.to(dtype).contiguous(memory_format=fmt)
                    for bench in (False, True):
                        torch.backends.cudnn.benchmark = bench
                        key = f"{layout}_{'16' if dtype == torch.float16 else '32'}{'_bench' if bench else ''}_ms"
                        entry[key] = timed(lambda: conv(inp))
                    torch.backends.cudnn.benchmark = False
            entry["conv"] = f"{type(what).__name__} {what.in_channels}->{what.out_channels} k{what.kernel_size[1]} " \
                            f"s{what.stride[1]} d{what.dilation[1]}"
            half = x.half().contiguous(memory_format=torch.channels_last)
            if what.dilation[1] > 1:
                phased = F.Phased(copy.deepcopy(what).half())
                entry["phased_16_ms"] = timed(lambda: phased(half))
                entry["phased_error"] = float((phased(half).float() - copy.deepcopy(what).float()(x.float())).abs().max())
            if name == "last":
                wide = F._Last(copy.deepcopy(what).half())
                entry["wide_16_ms"] = timed(lambda: wide(half))
        for key, value in entry.items():
            if key.endswith("_ms"):
                totals[key] = totals.get(key, 0.0) + value
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in entry.items()}), flush=True)
        report["ops"].append(entry)
    report["totals_ms"] = totals
    print("totals:", json.dumps({k: round(v, 2) for k, v in totals.items()}))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_decoder.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
