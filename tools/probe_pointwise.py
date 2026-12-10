"""The decoder's elementwise passes (a Snake; a sum and the Snake of it) on the tensors of a 4 x 766 decode: the
kernels of mtsidon_fast.fused (flat since this probe; before it, over [rows, 32 channels] tiles: 2.0 TB/s at 96
channels), flat kernels with and without masks, kernels over whole rows, and the kernels torch.compile generates
(whose source is printed for the narrowest layer). Bytes moved per second tell how far each is from the memory.

    python tools/probe_pointwise.py --out outputs/pointwise
"""

import argparse
import json
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

from mtsidon_fast import fused as F
from mtsidon_fast.fused import _sin2


@triton.jit
def _flat(X, Y, A, R, N, C: tl.constexpr, MASK: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = offs % C
    if MASK:
        x = tl.load(X + offs, mask=offs < N, other=0.0).to(tl.float32)
    else:
        x = tl.load(X + offs).to(tl.float32)
    y = (x + tl.load(R + channel) * _sin2(x * tl.load(A + channel), True)).to(Y.dtype.element_ty)
    if MASK:
        tl.store(Y + offs, y, mask=offs < N)
    else:
        tl.store(Y + offs, y)


@triton.jit
def _rows(X, Y, A, R, ROWS, C: tl.constexpr, BR: tl.constexpr):
    """Whole rows per program, the channels in three groups of a power of two; no masks (ROWS a multiple of BR)."""
    CB: tl.constexpr = C // 3
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    for j in tl.static_range(3):
        cols = j * CB + tl.arange(0, CB)
        index = rows[:, None] * C + cols[None, :]
        x = tl.load(X + index).to(tl.float32)
        y = x + tl.load(R + cols)[None, :] * _sin2(x * tl.load(A + cols)[None, :], True)
        tl.store(Y + index, y.to(Y.dtype.element_ty))


@triton.jit
def _add_flat(H, X, XO, UO, A, R, N, C: tl.constexpr, BLOCK: tl.constexpr):
    """XO = X + H and UO = snake(XO), flat, masked."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < N
    channel = offs % C
    x = tl.load(X + offs, mask=live, other=0.0).to(tl.float32) + tl.load(H + offs, mask=live, other=0.0).to(tl.float32)
    tl.store(XO + offs, x.to(XO.dtype.element_ty), mask=live)
    tl.store(UO + offs, (x + tl.load(R + channel) * _sin2(x * tl.load(A + channel), True)).to(UO.dtype.element_ty),
             mask=live)


def snake_fn(x, alpha, recip):
    f = x.float()
    s = torch.sin(f * alpha)
    return (f + recip * s * s).to(x.dtype)


def add_snake_fn(h, x, alpha, recip):
    f = x.float() + h.float()
    s = torch.sin(f * alpha)
    return f.to(x.dtype), (f + recip * s * s).to(x.dtype)


def timed(fn, repeat: int = 9) -> float:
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
    args = parser.parse_args()
    report = {"gpu": torch.cuda.get_device_name(), "shapes": {}}
    compiled_snake = torch.compile(snake_fn, dynamic=True)
    compiled_add = torch.compile(add_snake_fn, dynamic=True)
    for channels, length in ((96, 367680), (192, 122560), (384, 30640), (768, 6128)):
        if channels == 96:
            torch._logging.set_logs(output_code=True)
        shape = (4, channels, 1, length)
        make = lambda: (torch.randn(shape, device="cuda") * 0.5).half().contiguous(  # noqa: E731
            memory_format=torch.channels_last)
        x, h = make(), make()
        y, u = torch.empty_like(x), torch.empty_like(x)
        alpha = torch.rand(channels, device="cuda") + 0.5
        recip = alpha.reciprocal()
        a4, r4 = alpha.view(1, -1, 1, 1), recip.view(1, -1, 1, 1)
        n = x.numel()
        megabytes = n * 2 / 1e6
        want = snake_fn(x, a4, r4)
        entry = {}

        def record(name, fn, streams, check=None):
            try:
                ms = timed(fn)
                entry[name] = {"ms": ms, "tb_per_s": streams * megabytes / ms / 1e3}
                if check is not None:
                    entry[name]["max_diff"] = float((check().float() - want.float()).abs().max())
            except Exception as error:  # noqa: BLE001 - a kernel that does not compile is a result
                entry[name] = {"error": f"{type(error).__name__}: {str(error)[:300]}"}

        record("fused.snake, out of place", lambda: F.snake(x, alpha, recip, y), 2, lambda: y)
        scratch = x.clone()
        record("fused.snake, in place", lambda: F.snake(scratch, alpha, recip), 2)
        for block in (1024, 2048, 4096, 8192):
            for warps in (4, 8):
                for mask in (True, False):
                    if not mask and n % block:
                        continue
                    record(f"flat {block} x{warps}{'' if mask else ' unmasked'}",
                           lambda: _flat[(triton.cdiv(n, block),)](x, y, alpha, recip, n, C=channels, MASK=mask,
                                                                   BLOCK=block, num_warps=warps), 2, lambda: y)
        rows = n // channels
        for br, warps in ((16, 4), (32, 4), (64, 4), (64, 8)):
            if rows % br == 0:
                record(f"rows {br} x{warps} unmasked",
                       lambda: _rows[(rows // br,)](x, y, alpha, recip, rows, C=channels, BR=br, num_warps=warps), 2,
                       lambda: y)
        record("compiled snake", lambda: compiled_snake(x, a4, r4), 2, lambda: compiled_snake(x, a4, r4))
        record("copy (clone)", lambda: x.clone(), 2)
        record("add_ then fused.snake (now)", lambda: (y.copy_(h).add_(x), F.snake(y, alpha, recip, u)), 7)
        record("add_ alone", lambda: scratch.add_(h), 3)
        for block in (1024, 2048, 4096):
            for warps in (4, 8):
                record(f"add + snake flat {block} x{warps}",
                       lambda: _add_flat[(triton.cdiv(n, block),)](h, x, y, u, alpha, recip, n, C=channels,
                                                                   BLOCK=block, num_warps=warps), 4)
        record("compiled add + snake", lambda: compiled_add(h, x, a4, r4), 4)
        out = compiled_add(h, x, a4, r4)
        entry["compiled add + snake"]["layout"] = [bool(t.is_contiguous(memory_format=torch.channels_last)) for t in out]
        if channels == 96:
            torch._logging.set_logs(output_code=False)
        report["shapes"][f"{channels}x{length}"] = entry
        print(f"== {channels} channels, 4 x {length} ({megabytes:.0f} MB a tensor)", flush=True)
        for name, value in entry.items():
            print(f"   {name:36s} " + (f"{value['ms']:7.3f} ms  {value['tb_per_s']:5.2f} TB/s  "
                                         f"{value.get('max_diff', '')} {value.get('layout', '')}"
                                         if "ms" in value else value["error"]), flush=True)
        del x, h, y, u, scratch, want
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_pointwise.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
