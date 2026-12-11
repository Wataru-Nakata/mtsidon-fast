"""Does a faster configuration change what is restored? Word error rate and speaker similarity on LibriSpeech.

Two sets from LibriSpeech test-clean (MTSIDON_FAST_LIBRISPEECH), chosen deterministically:
  single  N utterances, each restored as one speaker (separate(..., speakers=1));
  pairs   N mixtures of two utterances of different speakers at equal level, the second starting at the middle of
          the first, restored as two speakers (separate(..., speakers=2)).
Each restored track is transcribed with Whisper large-v3 (greedy) and scored against the utterance's transcript
with Whisper's English normalizer; for a pair the assignment of tracks to utterances with fewer errors counts.
Speaker similarity is the cosine of WavLM-SV embeddings of a track and its clean utterance.

    python tools/quality.py --out <dir> --name fast --options '{}'
    python tools/quality.py --out <dir> --name exact --exact
    python tools/quality.py --out <dir> --summarize exact fast ...

A run writes <out>/quality_<name>.json and the tracks (float16) to --scratch for the summary's SNR against the
first configuration.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

EXACT = dict(dtype="float32", decoder_backend="torch", diarizer_backend="torch", graphs=False, compile=False,
             fast_kernels=False)


def edits(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def utterances(root: Path, count: int, low: float = 4.0, high: float = 18.0) -> list[dict]:
    import soundfile as sf

    text = {}
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            key, _, words = line.partition(" ")
            text[key] = words
    files = [p for p in sorted(root.rglob("*.flac")) if low <= sf.info(str(p)).duration <= high]
    step = len(files) / count
    chosen = [files[int(i * step)] for i in range(count)]
    return [{"id": p.stem, "path": p, "speaker": p.stem.split("-")[0], "text": text[p.stem]} for p in chosen]


def pairs(items: list[dict]) -> list[tuple[int, int]]:
    n, out = len(items), []
    for i in range(n):
        j = (i + n // 2) % n
        while items[j]["speaker"] == items[i]["speaker"]:
            j = (j + 1) % n
        out.append((i, j))
    return out


def mix(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two utterances -> (mixture, a in the mixture, b in the mixture): equal RMS, b starting at the middle of a."""
    b = b * (a.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-8))
    start = a.numel() // 2
    total = max(a.numel(), start + b.numel())
    first, second = torch.zeros(total), torch.zeros(total)
    first[:a.numel()] = a
    second[start:start + b.numel()] = b
    return first + second, first, second


class Whisper:
    def __init__(self, name: str = "openai/whisper-large-v3"):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.processor = WhisperProcessor.from_pretrained(name)
        try:
            self.model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float16)
        except TypeError:
            self.model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16)
        self.model = self.model.cuda().eval()

    @torch.no_grad()
    def __call__(self, waves16: list[np.ndarray], batch: int = 16) -> list[str]:
        out = []
        for a in range(0, len(waves16), batch):
            features = self.processor(waves16[a:a + batch], sampling_rate=16000, return_tensors="pt").input_features
            ids = self.model.generate(features.cuda().half(), language="en", task="transcribe", num_beams=1,
                                      max_new_tokens=220)
            out += self.processor.batch_decode(ids, skip_special_tokens=True)
        return out

    def words(self, text: str) -> list[str]:
        return self.processor.tokenizer.normalize(text).split()


class Verifier:
    def __init__(self, name: str = "microsoft/wavlm-base-plus-sv"):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.extractor = AutoFeatureExtractor.from_pretrained(name)
        self.model = WavLMForXVector.from_pretrained(name).cuda().eval()

    @torch.no_grad()
    def __call__(self, wave16: np.ndarray) -> torch.Tensor:
        inputs = self.extractor(wave16, sampling_rate=16000, return_tensors="pt", padding=True)
        out = self.model(**{k: v.cuda() for k, v in inputs.items()}).embeddings
        return torch.nn.functional.normalize(out.float(), dim=-1)[0].cpu()


def run(args):
    import soundfile as sf

    from mtsidon_fast import MTSidon
    from mtsidon_fast.audio import resample

    options = {**(EXACT if args.exact else {}), **json.loads(args.options)}
    items = utterances(Path(args.librispeech), args.utterances)
    clean = [torch.from_numpy(sf.read(str(u["path"]), dtype="float32")[0]) for u in items]
    m = MTSidon.from_pretrained(args.model, diarizer=args.diarizer, **options)
    tracks, seconds, audio = {"single": [], "pairs": []}, {"single": [], "pairs": []}, {"single": 0.0, "pairs": 0.0}
    sources = {"single": [], "pairs": []}

    def restore(wave, speakers):
        """separate(), or with --given: restore() with the activities separate() used, soft or cut at 0.5."""
        result = m.separate(wave, 16000, speakers=speakers)
        if args.given is None:
            return result.tracks
        activities = result.activities if args.given == "soft" else (result.activities > 0.5).float()
        return m.restore(wave, 16000, activities=activities).tracks

    def restore_all(name, waves, speakers):
        """Each input by a call of its own, or with --batch N: N inputs per separate_batch call."""
        size = args.batch or 1
        for a in range(0, len(waves), size):
            part = waves[a:a + size]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.batch:
                outs = [r.tracks for r in m.separate_batch(part, 16000, speakers=speakers)]
            else:
                outs = [restore(part[0], speakers)]
            seconds[name].append(time.perf_counter() - t0)
            audio[name] += sum(w.numel() for w in part) / 16000
            tracks[name] += outs

    restore_all("single", clean, 1)
    sources["single"] = [[i] for i in range(len(clean))]
    sources["pairs"] = [[i, j] for i, j in pairs(items)]
    restore_all("pairs", [mix(clean[i], clean[j])[0] for i, j in sources["pairs"]], 2)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del m
    torch.cuda.empty_cache()
    whisper, verifier = Whisper(), Verifier()
    reference = [whisper.words(u["text"]) for u in items]
    embedding = [verifier(w.numpy()) for w in clean]
    report = {"name": args.name, "options": options, "utterances": len(items), "peak_memory_gb": peak, "sets": {}}
    for name in ("single", "pairs"):
        flat = [resample(t, 24000, 16000).numpy() for out in tracks[name] for t in out]
        texts = iter(whisper(flat))
        embeds = iter(verifier(w) for w in flat)
        errors = words = 0
        similarity, hypotheses = [], []
        for out, source in zip(tracks[name], sources[name]):
            hyps = [whisper.words(next(texts)) for _ in out]
            embs = [next(embeds) for _ in out]
            best = None
            for order in itertools.permutations(range(len(out)), len(source)):
                cost = sum(edits(reference[s], hyps[k]) for s, k in zip(source, order))
                if best is None or cost < best[0]:
                    best = (cost, order)
            errors += best[0]
            words += sum(len(reference[s]) for s in source)
            similarity += [float(embs[k] @ embedding[s]) for s, k in zip(source, best[1])]
            hypotheses.append([" ".join(hyps[k]) for k in best[1]])
        times = sorted(seconds[name])
        report["sets"][name] = {
            "wer": errors / words, "errors": errors, "words": words, "similarity": float(np.mean(similarity)),
            "hypotheses": hypotheses, "audio_seconds": audio[name], "seconds": sum(times),
            "median_seconds": times[len(times) // 2], "slowest_seconds": times[-5:],
            "rtfx_total": audio[name] / sum(times),
            "rtfx_steady": audio[name] / (len(times) * times[len(times) // 2])}
        print(name, json.dumps({k: v for k, v in report["sets"][name].items() if k != "hypotheses"}))
    if args.name == "exact" or args.clean:  # the clean utterances themselves, once
        texts = whisper([w.numpy() for w in clean])
        errors = sum(edits(r, whisper.words(t)) for r, t in zip(reference, texts))
        report["clean_wer"] = errors / sum(len(r) for r in reference)
        print("clean utterances: WER", report["clean_wer"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"quality_{args.name}.json").write_text(json.dumps(report, indent=1))
    if args.scratch:
        Path(args.scratch).mkdir(parents=True, exist_ok=True)
        torch.save({k: [t.half() for t in v] for k, v in tracks.items()}, Path(args.scratch) / f"tracks_{args.name}.pt")
    print("QUALITY DONE", args.name)


def summarize(args):
    base_name = args.summarize[0]
    reports = {n: json.loads((args.out / f"quality_{n}.json").read_text()) for n in args.summarize}
    base_tracks = None
    if args.scratch and (Path(args.scratch) / f"tracks_{base_name}.pt").exists():
        base_tracks = torch.load(Path(args.scratch) / f"tracks_{base_name}.pt")
    summary = {}
    for name, report in reports.items():
        entry = {}
        tracks = None
        if base_tracks is not None and (Path(args.scratch) / f"tracks_{name}.pt").exists():
            tracks = torch.load(Path(args.scratch) / f"tracks_{name}.pt")
        for key, s in report["sets"].items():
            base = reports[base_name]["sets"][key]
            changed = sum(a != b for a, b in zip(s["hypotheses"], base["hypotheses"]))
            entry[key] = {"wer": s["wer"], "similarity": s["similarity"], "transcripts_differing_from_" + base_name:
                          changed, "items": len(s["hypotheses"]), "rtfx_steady": s["rtfx_steady"],
                          "rtfx_total": s["rtfx_total"]}
            if tracks is not None:
                snrs = []
                for a, b in zip(tracks[key], base_tracks[key]):
                    if a.shape == b.shape:
                        a, b = a.double(), b.double()
                        noise = (a - b).square().sum(-1)
                        snrs += (10 * torch.log10(b.square().sum(-1) / noise.clamp_min(1e-20))).tolist()
                entry[key]["median_snr_db_against_" + base_name] = float(np.median(snrs)) if snrs else None
            print(name, key, json.dumps(entry[key]))
        summary[name] = entry
    if "clean_wer" in reports[base_name]:
        summary["clean_wer"] = reports[base_name]["clean_wer"]
        print("clean utterances: WER", summary["clean_wer"])
    (args.out / "quality_summary.json").write_text(json.dumps(summary, indent=1))
    print("QUALITY SUMMARY DONE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MTSIDON_FAST_MODEL", "sarulab-speech/MT-Sidon"))
    parser.add_argument("--diarizer", default=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    parser.add_argument("--librispeech", default=os.environ.get("MTSIDON_FAST_LIBRISPEECH"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", default=None, help="directory for the restored tracks (large)")
    parser.add_argument("--name", default="fast")
    parser.add_argument("--options", default="{}")
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--given", choices=("soft", "binary"), default=None,
                        help="restore() with the diarizer's activities given, as probabilities or cut at 0.5 "
                             "(the times then include the separate() call that produced them)")
    parser.add_argument("--batch", type=int, default=None, help="restore this many inputs per separate_batch call")
    parser.add_argument("--clean", action="store_true", help="also score the clean utterances")
    parser.add_argument("--utterances", type=int, default=200)
    parser.add_argument("--summarize", nargs="+", default=None)
    args = parser.parse_args()
    summarize(args) if args.summarize else run(args)


if __name__ == "__main__":
    main()
