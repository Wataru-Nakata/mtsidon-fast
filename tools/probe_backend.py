"""The conditioner's attention on long inputs: w2v-bert-fast's fused Triton kernel (the default) against its
decomposition into two causal passes of PyTorch's FlashAttention kernel and a band (`backend="flash"`), alone
and inside the whole conditioner pass, with the difference of the outputs.

    python tools/probe_backend.py --out outputs/backend
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from mtsidon_fast import MTSidon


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
    parser.add_argument("--shapes", default="4x6000,4x3000,2x6000,1x6000,8x1500")
    args = parser.parse_args()
    from w2vbert_fast.attention import _causal_forward, relative_key_attention
    from w2vbert_fast.triton_attention import fused_relative_key_attention

    report = {"gpu": torch.cuda.get_device_name(), "attention": {}, "conditioner": {}}
    m = MTSidon.from_pretrained(args.model)
    c = m.conditioner
    modules = [x for x in c.model.modules() if hasattr(x, "fast_backend")]
    embedding = modules[0].distance_embedding.weight.detach()
    left, right = modules[0].left_max_position_embeddings, modules[0].right_max_position_embeddings
    print(f"{len(modules)} attention modules, left {left}, right {right}, embedding {tuple(embedding.shape)} "
          f"{embedding.dtype}", flush=True)
    with torch.no_grad():
        for shape in args.shapes.split(","):
            rows, frames = (int(v) for v in shape.split("x"))
            q, k, v = (torch.randn(rows, 16, frames, 64, device="cuda").half() for _ in range(3))
            scale = 1.0 / math.sqrt(64)
            entry = {}
            want = fused_relative_key_attention(q, k, v, embedding, left, right)
            entry["triton"] = timed(lambda: fused_relative_key_attention(q, k, v, embedding, left, right))
            got = relative_key_attention(q, k, v, embedding, left, right)
            entry["flash decomposition"] = timed(lambda: relative_key_attention(q, k, v, embedding, left, right))
            entry["difference"] = float((got.float() - want.float()).abs().max())
            entry["scale of the output"] = float(want.float().abs().mean())
            ql, kl, vl = q[:, :, left:].contiguous(), k[:, :, :frames - left].contiguous(), \
                v[:, :, :frames - left].contiguous()
            entry["one causal pass"] = timed(lambda: _causal_forward(ql, kl, vl, scale))
            entry["full pass without bias"] = timed(
                lambda: torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False, scale=scale))
            entry["flip and copy of q, k, v"] = timed(lambda: [t.flip(2).contiguous() for t in (q, k, v)])
            report["attention"][shape] = entry
            print(f"attention {shape}: " + json.dumps(entry), flush=True)
            del q, k, v, want, got, ql, kl, vl

        for shape in args.shapes.split(","):
            rows, frames = (int(v) for v in shape.split("x"))
            features = torch.randn(rows, frames, c.width, device="cuda")
            target = (torch.rand(rows, frames, device="cuda") > 0.5).float()
            background = (torch.rand(rows, frames, device="cuda") > 0.5).float()
            entry = {}
            outputs = {}
            for name, backend, call in (("triton, graph", "auto", "graph"), ("triton", "auto", "plain"),
                                        ("flash", "flash", "plain")):
                for module in modules:
                    module.fast_backend = backend
                try:
                    if call == "graph":
                        fn = lambda: c(features, target, background)  # noqa: E731
                    else:
                        fn = lambda: c._forward(features, target, background, None)  # noqa: E731
                    t0 = time.time()
                    outputs[name] = fn().float()
                    entry[name + ", first call s"] = time.time() - t0
                    entry[name] = timed(fn, 5)
                except Exception as error:  # noqa: BLE001 - a backend that does not run here is a result
                    entry[name] = f"{type(error).__name__}: {str(error)[:400]}"
            for module in modules:
                module.fast_backend = "auto"
            base = outputs.get("triton, graph")
            for name, value in outputs.items():
                if base is not None and name != "triton, graph":
                    noise = (value - base).pow(2).mean()
                    entry[name + ", snr dB against the graph pass"] = float(10 * torch.log10(base.pow(2).mean() / noise))
            report["conditioner"][shape] = entry
            print(f"conditioner {shape}: " + json.dumps(entry), flush=True)
            del features, target, background, outputs
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_backend.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
