"""Whole decodes of the fused decoder's variants: cuDNN or TensorRT convolutions in each block, the units' kernel
or a kernel per Snake, the polynomial or the library's sine; with the kernel's configuration per channel count
timed first. Time per decode, the share of the GPU's peak, and the signal-to-noise ratio against float32.

    python tools/probe_fused.py --out outputs/fused [--shapes 1x150,1x782,4x766,4x782,8x782,2x1532]
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from mtsidon_fast import fused as F
from mtsidon_fast import units
from mtsidon_fast.checkpoint import read_config, read_state, resolve
from mtsidon_fast.flops import decoder_per_frame
from mtsidon_fast.modules import Decoder, fold_weight_norm

CANDIDATES = ((16, 4), (32, 4), (64, 4), (64, 8), (128, 4), (128, 8))
VARIANTS = (
    ("cudnn", {}),
    ("kernel", dict(units="kernel")),
    ("engines", dict(engines=True)),
    ("engines, kernel", dict(units="kernel", engines=True)),
    ("engines, kernel below 768", dict(units=("cudnn", "kernel", "kernel", "kernel"), engines=True)),
    ("engines in blocks 1-3, kernel", dict(units="kernel", engines=True, engine_blocks=(1, 2, 3))),
    ("engines in blocks 2-3, kernel", dict(units="kernel", engines=True, engine_blocks=(2, 3))),
    ("engines in block 3, kernel", dict(units="kernel", engines=True, engine_blocks=(3,))),
)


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
    parser.add_argument("--shapes", default="1x150,1x782,4x766,4x782,8x782,2x1532")
    parser.add_argument("--peak", type=float, default=989e12)
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    directory = resolve(args.model)
    vae = read_config(directory)["vae"]
    module = Decoder(int(vae["latent_dim"]), int(vae["decoder_channels"]), vae.get("decoder_rates", (8, 5, 4, 3)))
    module.load_state_dict(fold_weight_norm(read_state(directory, "vae.decoder.")), strict=True)
    module = module.cuda().eval().requires_grad_(False)
    per_frame = decoder_per_frame(module)
    report = {"gpu": torch.cuda.get_device_name(), "configurations": {}, "decodes": {}, "sine": {}}
    args.out.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        # the kernel's configuration for each channel count, on the tensors of a 4 x 766 decode
        probe = F.FusedDecoder(module, torch.float16, units="kernel")
        rate = 1
        for index, kernels in enumerate(probe.kernels):
            rate *= probe.ups[index].stride[1]
            channels = kernels[0].channels
            shape = (4, channels, 1, 766 * rate)
            h, x = (torch.randn(shape, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                    for _ in range(2))
            u = torch.empty_like(x)
            times = {}
            for unit, label in ((kernels[0], "keeps"), (kernels[-1], "last")):
                for config in CANDIDATES:
                    try:
                        times[f"{label} {config}"] = timed(lambda: unit(h, x.clone(), u, config)) - timed(lambda: x.clone())
                    except Exception as error:  # noqa: BLE001 - a configuration that does not compile is a result
                        times[f"{label} {config}"] = f"{type(error).__name__}: {str(error)[:200]}"
            total = {config: sum(times[f"{label} {config}"] for label in ("keeps", "keeps", "last"))
                     for config in CANDIDATES if all(isinstance(times[f"{label} {config}"], float)
                                                     for label in ("keeps", "last"))}
            best = min(total, key=total.get)
            report["configurations"][channels] = {"times_ms": times, "best": best, "default": units.CONFIGS.get(channels)}
            print(f"{channels} channels: best {best} of", json.dumps(times), flush=True)
            units.CONFIGS[channels] = best
            del h, x, u
        del probe

        cache = args.out / "engines"
        decoders = {}
        for name, options in VARIANTS:
            try:
                t0 = time.time()
                options = dict(options)
                if options.pop("engines", False):
                    options.update(engines=(8, 782), cache=cache)
                decoders[name] = F.FusedDecoder(module, torch.float16, **options)
                print(f"built {name} in {time.time() - t0:.1f} s", flush=True)
            except Exception as error:  # noqa: BLE001 - a build failure is a result too
                print(f"{name} failed: {type(error).__name__}: {str(error)[:1500]}", flush=True)
        for shape in args.shapes.split(","):
            rows, frames = (int(v) for v in shape.split("x"))
            z = torch.randn(rows, module.model[0].in_channels, frames, device="cuda")
            reference = module(z)
            entry = {}
            for name, decoder in decoders.items():
                try:
                    ms = timed(lambda: decoder(z), 5)
                    entry[name] = {"ms": ms, "us_per_frame": 1e3 * ms / rows / frames,
                                   "snr_db": snr(decoder(z).float(), reference),
                                   "share_of_peak": 2 * per_frame * rows * frames / ms * 1e3 / args.peak}
                except Exception as error:  # noqa: BLE001
                    entry[name] = {"error": f"{type(error).__name__}: {str(error)[:600]}"}
            report["decodes"][shape] = entry
            print(f"{shape}:", json.dumps(entry), flush=True)
            del z, reference
        # the library's sine in the kernels, for the two ends of the range
        units.FAST_SIN = False
        z = torch.randn(4, module.model[0].in_channels, 766, device="cuda")
        reference = module(z)
        for name in ("cudnn", "engines, kernel"):
            if name in decoders:
                ms = timed(lambda: decoders[name](z), 5)
                report["sine"][name] = {"library_ms": ms, "library_snr_db": snr(decoders[name](z).float(), reference),
                                        "polynomial_ms": report["decodes"].get("4x766", {}).get(name, {}).get("ms")}
        units.FAST_SIN = True
        print("sine:", json.dumps(report["sine"]), flush=True)
    (args.out / "probe_fused.json").write_text(json.dumps(report, indent=1))
    print("PROBE DONE")


if __name__ == "__main__":
    main()
