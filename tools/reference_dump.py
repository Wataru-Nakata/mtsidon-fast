"""Run the public MT-Sidon implementation (the `sidon` package of https://github.com/sarulab-speech/Sidon) on the
cases of tools/cases.py and save what each stage produced, with its warm time on this GPU.

  python tools/reference_dump.py --model <release dir> --diarizer <Nemotron-3-Diarization.nemo> --out <dir>

--model and --diarizer default to MTSIDON_FAST_MODEL and MTSIDON_FAST_DIARIZER.

Runs in an environment with `sidon` importable. Each case gives <out>/<name>.pt: the raw input (as read, with its
rate), the prepared waveform, the input features, the diarizer's probabilities, the activities, the encoder
output (inputs of at most 30 s), the latents and the waveforms; times.json has the stage times. The staged calls
are checked against the public entry points (separate_window, separate_known, separate_recording).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import cases  # noqa: E402


def read(case: dict) -> tuple[torch.Tensor, int]:
    info = torchaudio.info(str(case["path"]))
    rate = info.sample_rate
    start = int(round(case["start"] * rate))
    frames = -1 if case["dur"] is None else int(round(case["dur"] * rate))
    wave, rate = torchaudio.load(str(case["path"]), frame_offset=start, num_frames=frames)
    if case.get("rate"):
        wave = torchaudio.functional.resample(wave, rate, case["rate"])
        rate = case["rate"]
    return wave, rate


class Clock:
    def __init__(self):
        self.times = {}

    def __call__(self, name, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - t0
        return out


@torch.inference_mode()
def window(model, wave, mode, clock, keep_condition):
    """The stages of separate_window / separate_known / restore on one prepared waveform [N] (at most 120 s)."""
    from sidon.dialoguesidon2.audio import extract_features
    from sidon.model.dialoguesidon2.functional import length_mask
    from sidon.model.mtsidon.speaker_kernel import SR, detected_activity, top_activity

    row = wave[None].to(model.device)
    lengths = torch.tensor([row.size(-1)], device=model.device)
    inputs, output_lengths = clock("features", lambda: extract_features(row, lengths, SR))
    frames = inputs["input_features"].size(1)
    probabilities = clock("diarizer", lambda: model.diarizer.speaker_probabilities(row, SR))
    fallback = False
    if mode in ("detect", "given"):
        target, background, score = detected_activity(probabilities[0].float(), frames, limit=model.max_speakers)
        kept = score > 0.5
        target, background = target[kept], background[kept]
        if target.size(0) == 0:
            fallback = True
            target, background, _ = detected_activity(probabilities[0].float(), frames, min_speech_s=0.0, limit=1)
    else:
        target, background = top_activity(probabilities.float(), int(mode), frames)
        target, background = target[0], background[0]
    latents, conditions = [], []
    for t, b in zip(target.split(model.max_speakers), background.split(model.max_speakers)):
        condition, sizes = clock("encoder", lambda: model.encode_targeted(inputs, t[None], b[None]))
        mask = length_mask(sizes, condition.size(2))
        latent = clock("readout", lambda: model.readout.predict(condition[0], mask.repeat_interleave(t.size(0), 0)))
        latents.append(latent)
        if keep_condition:
            conditions.append(condition[0].half().cpu())
    latent = torch.cat(latents)  # [K, T, D]
    sizes = torch.tensor([latent.size(1)], device=model.device)
    waves = clock("decoder", lambda: model.vae.decode(latent[None], sizes, output_lengths))[0]
    record = {"features": inputs["input_features"][0].cpu(), "mask": inputs["attention_mask"][0].cpu(),
              "probabilities": probabilities[0].float().cpu(), "target": target.cpu(), "background": background.cpu(),
              "latent": latent.float().cpu(), "waves": waves[:, :wave.numel()].float().cpu(), "fallback": fallback}
    if keep_condition:
        record["condition"] = torch.cat(conditions)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", default="all")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs per case after one warm-up")
    parser.add_argument("--only-silence", action="store_true",
                        help="save only the raw silence latent of long recordings (silence.pt)")
    args = parser.parse_args()
    import transformers

    from sidon.dialoguesidon2.infer import prepare
    from sidon.mtsidon import infer
    from sidon.mtsidon.release import load_model

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = load_model(args.model, "cuda", args.diarizer)
    load_seconds = time.perf_counter() - t0
    report = {"torch": torch.__version__, "transformers": transformers.__version__,
              "gpu": torch.cuda.get_device_name(), "load_seconds": load_seconds,
              "ssl_attention": model.cfg.get("ssl_attention", "relative_key"), "cases": {}}
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}))
    silence = model.vae.decoder_input(infer.silence_latent(model)[None])[0]
    torch.save({"silence": silence.float().cpu()}, args.out / "silence.pt")
    if args.only_silence:
        print("REFERENCE DUMP DONE")
        return
    for case in cases(args.cases):
        raw, rate = read(case)
        wave = prepare(raw, rate)[0]
        seconds = wave.numel() / 24000
        entry = {"seconds": seconds, "mode": case["mode"]}
        if seconds <= infer.MAX_SECONDS:
            record = window(model, wave, case["mode"], Clock(), seconds <= 30.5)  # warm-up, and the saved tensors
            best = None
            for _ in range(args.repeat):
                clock = Clock()
                window(model, wave, case["mode"], clock, False)
                if best is None or sum(clock.times.values()) < sum(best.values()):
                    best = clock.times
            entry["stages"] = best
            # the public entry points give the same waveforms
            if case["mode"] in ("detect", "given"):
                tracks, fallback = infer.separate_window(model, wave)
                assert fallback == record["fallback"]
            else:
                tracks = infer.separate_known(model, wave, int(case["mode"]))
            entry["entry_point_max_abs_difference"] = float((tracks - record["waves"]).abs().max())
            entry["speakers"] = int(record["waves"].size(0))
            # end to end as the command line runs it (prepared input to tracks on the CPU)
            times = []
            for _ in range(args.repeat):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                infer.separate(model, raw, rate, None if case["mode"] in ("detect", "given") else int(case["mode"]))
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            entry["end_to_end"] = min(times)
        else:
            clock = Clock()
            samples = wave.numel() // infer.HOP * infer.HOP
            probabilities = clock("diarizer", lambda: infer.diarize(model, wave[:samples], infer.SR))
            starts = infer.plan_windows(samples / infer.SR)
            windows = clock("windows", lambda: infer.window_latents(model, wave[:samples], probabilities, starts))
            latents = clock("join", lambda: infer.join_windows(model, windows, samples // infer.HOP))
            tracks = clock("decoder", lambda: {c: infer.decode_latent(model, z)[:samples]
                                               for c, z in latents.items()})
            order = infer.arrival_order(probabilities, list(tracks))
            waves = torch.stack([tracks[c] for c in order])
            record = {"probabilities": probabilities, "starts": starts, "channels": order,
                      "window_channels": [channels for _, channels, _ in windows],
                      "latent": torch.stack([latents[c] for c in order]).float().cpu(), "waves": waves}
            entry["stages"] = clock.times  # includes first-use costs of this length
            times = []
            for _ in range(max(1, args.repeat - 1)):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = infer.separate(model, raw, rate)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            entry["end_to_end"] = min(times)
            entry["entry_point_max_abs_difference"] = float((out - waves).abs().max())
            entry["speakers"] = len(order)
        record.update(raw=raw, rate=rate, wave=wave, mode=case["mode"], name=case["name"])
        torch.save(record, args.out / f"{case['name']}.pt")
        entry["rtfx"] = seconds / entry["end_to_end"]
        report["cases"][case["name"]] = entry
        print(case["name"], json.dumps(entry))
    report["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
    times = args.out / "times.json"
    if times.exists() and args.cases != "all":  # a dump of some cases adds to the earlier ones
        report["cases"] = {**json.loads(times.read_text())["cases"], **report["cases"]}
    times.write_text(json.dumps(report, indent=1))
    print("REFERENCE DUMP DONE")


if __name__ == "__main__":
    main()
