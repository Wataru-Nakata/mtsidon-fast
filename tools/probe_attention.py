"""How much of the relative-key attention kernel's time is the exponential: the kernel of w2v-bert-fast as it is,
with a polynomial exp2, and with no exponential at all (wrong values: the bound of what a cheaper one can save).

    python tools/probe_attention.py --out outputs/attention [--shapes 4x6000,8x1500,1x150]
"""

import argparse
import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path

import torch

FAST = '''
@triton.jit
def _exp2(x):
    """2^x for float32 x <= 0 to about 5e-5 relative (below half-precision rounding): x = k + f with k the nearest
    integer, a fourth-degree polynomial of 2^f on [-0.5, 0.5], and 2^k set in the exponent bits."""
    x = tl.maximum(x, -126.0)
    k = tl.floor(x + 0.5)
    f = x - k
    p = 1.0 + f * (0.6931471805599453 + f * (0.2402265069591007 + f * (0.05550410866482158 + f * 0.009618129107628477)))
    return p * ((k.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)
'''
NONE = '''
@triton.jit
def _exp2(x):
    return x
'''


def variant(source: str, tag: str, definition: str | None, directory: Path):
    """The kernel module from its source (written to a file: the kernel compiler reads functions' sources), its
    custom operators under another name, with exp2 replaced."""
    if definition is not None:
        marker = "LOG2E = 1.4426950408889634\n"
        assert source.count(marker) == 1 and "tl.math.exp2(" in source
        source = source.replace("tl.math.exp2(", "_exp2(").replace(marker, marker + definition)
    assert '"w2vbert_fast::' in source
    source = source.replace('"w2vbert_fast::', f'"probe_attention_{tag}::')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"probe_attention_{tag}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shapes", default="4x6000,8x1500,1x150")
    parser.add_argument("--peak", type=float, default=989e12)
    args = parser.parse_args()
    import w2vbert_fast.triton_attention as original

    source = inspect.getsource(original)
    kernels = args.out / "kernels"
    modules = {"library exp2": variant(source, "base", None, kernels),
               "polynomial exp2": variant(source, "fast", FAST, kernels),
               "no exponential": variant(source, "none", NONE, kernels)}
    heads, dim, left, right = 16, 64, 64, 8
    report = {"gpu": torch.cuda.get_device_name(), "shapes": {}}
    for shape in args.shapes.split(","):
        batch, frames = (int(v) for v in shape.split("x"))
        generator = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = (torch.randn(batch, heads, frames, dim, device="cuda", generator=generator).half() for _ in range(3))
        embedding = (torch.randn(left + right + 1, dim, device="cuda", generator=generator) * 0.3).half()
        lengths = torch.full((batch,), frames, device="cuda", dtype=torch.int32)
        flops = 2 * 2 * batch * heads * frames * frames * dim
        entry, outputs = {}, {}
        for name, module in modules.items():
            try:
                out = torch.empty_like(q)
                run = lambda: module._attention_forward(q, k, v, embedding, lengths, left, right, out)  # noqa: E731
                ms = timed(run)
                outputs[name] = out.float().clone()
                entry[name] = {"ms": ms, "tflops": flops / ms / 1e9, "share_of_peak": flops / ms * 1e3 / args.peak,
                               "configuration": str(module._forward.best_config)}
            except Exception as error:  # noqa: BLE001 - a failure is a result too
                entry[name] = {"error": f"{type(error).__name__}: {str(error)[:800]}"}
        if "library exp2" in outputs and "polynomial exp2" in outputs:
            a, b = outputs["library exp2"], outputs["polynomial exp2"]
            entry["polynomial exp2"]["max_abs_diff"] = float((a - b).abs().max())
            entry["polynomial exp2"]["snr_db"] = float(10 * torch.log10(a.pow(2).sum() / (a - b).pow(2).sum().clamp_min(1e-30)))
            # against float64 dense attention on a piece, to see which of the two is nearer the truth
            if frames <= 1500:
                qd, kd, vd = (t[:1].double() for t in (q, k, v))
                scores = qd @ kd.transpose(-1, -2)
                index = (torch.arange(frames, device="cuda")[None, :] - torch.arange(frames, device="cuda")[:, None]
                         ).clamp(-left, right) + left
                bias = (qd @ embedding.double().T)[..., None, :].expand(-1, -1, -1, frames, -1)
                bias = torch.gather(bias, -1, index[None, None, :, :, None].expand(1, heads, -1, -1, 1))[..., 0]
                truth = torch.softmax((scores + bias) / dim ** 0.5, -1) @ vd
                for name in ("library exp2", "polynomial exp2"):
                    d = outputs[name][:1].double() - truth
                    entry[name]["snr_to_float64_db"] = float(10 * torch.log10(truth.pow(2).sum() / d.pow(2).sum()))
        report["shapes"][shape] = entry
        print(shape, json.dumps(entry), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_attention.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
