# mtsidon-fast

Fast standalone inference for [MT-Sidon](https://huggingface.co/sarulab-speech/MT-Sidon): from a degraded
monaural recording of one or several speakers to one restored 24 kHz track per speaker.

It runs the released weights, with two ways to say who speaks when:

- `separate(audio)`: the built-in diarizer ([Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization))
  finds the speakers.
- `restore(audio, activities=...)` or `restore(audio, segments=...)`: the diarization is given, as frame-level
  activities or as segments (an RTTM file, for example). The diarizer is not loaded.

On one NVIDIA H200 it is about 4 to 9 times faster than MT-Sidon's public implementation, and it has an exact mode that
reproduces that implementation to rounding.

<!-- speed table: tools/parity.py, fast mode -->
| input | speakers | public implementation | mtsidon-fast | speed-up | times real time |
|---|---|---|---|---|---|
| 3 s | 1 | 44.8 ms | 11.8 ms | 3.8 | 254 |
| 10 s | 1 | 65.5 ms | 13.7 ms | 4.8 | 732 |
| 30 s | 2 | 302 ms | 40.5 ms | 7.5 | 741 |
| 30 s | 6 (`speakers=6`) | 889 ms | 114 ms | 7.8 | 264 |
| 60 s | 2 | 644 ms | 81.5 ms | 7.9 | 736 |
| 120 s | 4 | 2923 ms | 325 ms | 9.0 | 369 |
| 300 s (30 s windows) | 4 | 4913 ms | 668 ms | 7.4 | 450 |

End to end from a waveform on the GPU to the tracks, built-in diarizer included, in steady state (see
[First calls](#first-calls)). Both columns were measured on the same GPU, the public implementation in float32 as
released. Times vary by several percent between runs (the 120 s input took 325 to 352 ms over four runs), and
the tables below come from different runs. Peak GPU memory over these inputs: about 5 GB (public implementation:
22.1 GB).

## Install

```bash
uv sync            # in a clone; or: pip install -e .
```

Linux, an NVIDIA GPU, Python 3.10 or newer. The measurements here were made with PyTorch 2.14.1, TensorRT 11.4,
Triton 3.8 and transformers 5.27 (`uv.lock`). The weights are downloaded from the Hugging Face Hub on first use.

## Use

```python
from mtsidon_fast import MTSidon, read_rttm

model = MTSidon.from_pretrained()                 # sarulab-speech/MT-Sidon

# 1. the built-in diarizer finds the speakers
result = model.separate("meeting.wav")
result.tracks                                     # [speakers, samples] float32 at 24 kHz, in order of arrival
result.probabilities                              # the diarizer's output [frames at 10 ms, 8]
result = model.separate(wave, 16000, speakers=3)  # samples and their rate; a known speaker count

# 2. the diarization is given
result = model.restore("meeting.wav", segments=read_rttm("meeting.rttm"))
result = model.restore(wave, 16000, activities=activities, frame_seconds=0.01)   # [speakers, frames] in [0, 1]
```

```bash
mtsidon-fast meeting.wav --out out/                       # one file per speaker and a JSON summary
mtsidon-fast meeting.wav --out out/ --rttm meeting.rttm
mtsidon-fast meeting.wav --out out/ --activities a.npy --frame-seconds 0.01
mtsidon-fast meeting.wav --out out/ --exact               # float32 PyTorch throughout
```

What the two calls do:

- **`separate`**, inputs of at most 120 s: one pass. The detected speakers are the diarizer's channels with more
  than 1 s of activity above 0.5, the four most active if there are more, in order of arrival. If nobody is
  detected the most active channel is restored. With `speakers=N` the N most active channels are restored. These are
  the rules of the public implementation.
- **`separate`**, longer inputs: one streaming diarizer pass over the recording, then 30 s windows, each restoring
  the speakers detected in it. A diarizer channel names one speaker over the whole recording.
- **`restore`**: every given speaker is restored. A speaker's background is the maximum over the other given
  speakers, and over `others=` (speakers that are present but not wanted). Inputs longer than 120 s are restored
  in 30 s windows, a speaker in the windows where it is active.

Both return a `Result` (`tracks`, `sample_rate`, `speakers`, `probabilities`, `activities`, `nobody_detected`).

## Where the time goes, and what removes it

MT-Sidon is three networks: the diarizer, the conditioner (w2v-BERT 2.0's 24 layers with the speaker kernels, one
row per speaker) and the waveform decoder (one row per speaker). In the public implementation the conditioner and
the decoder take about half of the time each.

| stage (ms) | 3 s, 1 speaker | 30 s, 2 speakers | 120 s, 4 speakers |
|---|---|---|---|
| diarizer: public / here | 8.3 / 5.2 | 9.0 / 6.8 | 21.1 / 20.4 |
| conditioner: public / here | 17.2 / 2.6 | 137 / 11.0 | 1650 / 120 |
| decoder: public / here | 8.6 / 2.3 | 147 / 20.5 | 1233 / 168 |

**Conditioner.** Half precision. [w2v-bert-fast](https://github.com/Wataru-Nakata/w2v-bert-fast)'s fused Triton
kernels for the relative-position attention and the causal depthwise convolution. Each layer compiled with
`torch.compile`. The whole pass (feature projection, speaker kernels, 24 layers, readout) captured once per input
shape as a CUDA graph and replayed. Shapes are rounded up to buckets (25 frames; 1, 2, 4 or 8 rows) and the
padding is masked, so a few graphs serve every input and the valid positions do not change.

**Decoder.** The decoder is a stack of convolutions and Snake activations, `x + sin(αx)² / α`. At 24 kHz a Snake is
several elementwise passes over hundreds of megabytes: in a TensorRT engine of the decoder, 23 of 32 ms are spent in
them and 9 ms in the convolutions (4 speakers, 15 s). Here every Snake is one Triton kernel that reads each element
once and writes it once, in place where it can, computing in float32 on float16 storage: 3.9 ms for all Snakes,
against 19 ms as PyTorch operations. The convolutions run in cuDNN in half precision on channels-last tensors.
Two of cuDNN's choices are replaced, each where the alternative is at least 1.5 times faster when both are timed
as the model is loaded.
Dilated convolutions, some of which cuDNN runs hundreds of times slower than undilated ones in half precision
(132 ms against 0.19 ms for one of them), are computed as undilated convolutions on a view of the same memory
(`mtsidon_fast.fused.Phased`). The last convolution gets eight output channels instead of one (0.16 ms against
1.04 ms). Long latents are decoded in pieces of 15 s with 16 frames of context, which gives the samples of a
single decode.

**Diarizer.** [nemotron-diar-trt](https://github.com/Wataru-Nakata/nemotron-diar-trt)'s TensorRT encoder, in
float32, and its streaming pass for long recordings.

What each part buys, end to end, with one part changed at a time:

| configuration (ms) | 3 s, 1 speaker | 30 s, 2 speakers | 120 s, 4 speakers |
|---|---|---|---|
| default | 11.4 | 42.4 | 342 |
| no CUDA graphs (`graphs=False`) | 21.6 | 43.8 | 340 |
| layers not compiled (`compile=False`) | 12.5 | 44.8 | 357 |
| transformers' attention and convolution, not compiled (`fast_kernels=False`) | 14.1 | 97.9 | 1315 |
| conditioner in float32 (`dtype="float32"`) | 20.7 | 165 | 1686 |
| decoder: TensorRT engine, float16 (`decoder_backend="trt"`) | 11.3 | 50.8 | 422 |
| decoder: PyTorch, float16 | 13.7 | 91.2 | 729 |
| decoder: PyTorch, float32 | 18.6 | 167 | 1373 |
| diarizer: TensorRT float16 (`diarizer_dtype="float16"`) | 8.9 | 37.8 | 321 |
| diarizer: PyTorch (`diarizer_backend="torch"`) | 14.5 | 43.9 | 342 |

The four techniques, where each is used and where it is not:

| technique | used for | measured effect | not used for |
|---|---|---|---|
| Triton kernels | the conditioner's attention and convolution; the decoder's Snake | conditioner 1101 → 138 ms (120 s, 4 speakers); Snakes 19 → 3.9 ms (15 s, 4 speakers) | the decoder's convolutions: cuDNN's are faster |
| CUDA graph replay | the conditioner pass | 12.8 → 2.6 ms at 3 s; nothing from about 30 s on, where the pass is bound by its arithmetic | the decoder: its shapes follow the input length exactly, so they are not bucketed. A graph could remove at most the fixed cost of a decode, about 1.6 ms per call, which matters below about 10 s |
| TensorRT | the diarizer's encoder; the decoder, as an option | diarizer 8.9 → 5.0 ms at 3 s (2.2 ms in float16) | the decoder by default: 255 ms against 181 ms (120 s, 4 speakers), because the engine runs a Snake as several passes, with format conversions around the convolutions when the Snake is given to it as one layer. The conditioner: not tried, an engine would run the attention as transformers writes it |
| one kernel for a whole pass ("megakernel") | nothing: not built | its ceiling was measured instead. A replayed conditioner pass with almost nothing to compute (0.5 s, one row) takes 2.2 ms, against 10.2 ms launched kernel by kernel. That 2.2 ms is all a single kernel could remove, and only on the shortest inputs: from 30 s on the pass costs 0.2 to 0.3 ms per second of audio and row. For the decoder the same ceiling is its fixed cost, about 1.6 ms per call. The Snake kernel is the decoder's fused kernel | |

## Accuracy

**Exact mode** (`--exact`, or `dtype="float32", decoder_backend="torch", diarizer_backend="torch", graphs=False,
compile=False, fast_kernels=False`) performs the public implementation's computation. Against that implementation
on 12 inputs (3 s to 300 s, 1 to 6 speakers, 16 and 44.1 kHz, detected, counted and given speakers): the same
speakers in the same order, equal activities, the diarizer's probabilities equal (within 1e-4 in the streaming
pass, no frame on the other side of 0.5), latents at 133 to 148 dB, waveforms at 73 to 100 dB.

**Default mode**, against the public implementation on the same inputs: the same speakers and equal activities,
latents at 43 to 59 dB, waveforms at 26 to 38 dB. The decoder turns a latent difference into a waveform difference
about 20 dB larger, so what the difference does to the result was measured on speech: 200 utterances of LibriSpeech
test-clean restored as one speaker, and 200 mixtures of two of them restored as two, transcribed with Whisper
large-v3, speaker similarity by WavLM-SV against the clean utterance.

| | one speaker: WER | similarity | two speakers: WER | similarity |
|---|---|---|---|---|
| clean utterances | 1.55 % | | | |
| exact mode | 1.69 % | 0.985 | 2.00 % | 0.980 |
| default | 1.69 % | 0.985 | 2.08 % | 0.980 |
| default, TensorRT decoder | 1.69 % | 0.985 | 2.07 % | 0.980 |
| default, conditioner in bfloat16 | 1.69 % | 0.985 | 2.08 % | 0.980 |
| default, diarizer in float16 | 1.69 % | 0.985 | 2.06 % | 0.980 |

The transcripts of the default mode and of exact mode are the same for all 200 single utterances and differ for 4
of the 200 mixtures (185 against 178 word errors in 8880 words). The median difference between the two modes'
waveforms is 32 dB below the signal.

**A given diarization.** `restore()` with the activities that `separate()` used, on the same two sets: given as
probabilities, 1.69 % and 2.06 %; cut at 0.5, which is what segments or an RTTM file give, 1.71 % and 2.02 %.
Similarity is 0.985 and 0.980 in both. The waveforms are not the ones of `separate()` (a median of 35 dB below the
signal with probabilities, 19 to 24 dB with binary activities), but they are as accurate.

Choices made on these measurements:

- **Conditioner in float16, not bfloat16**: the same speed, and waveforms about 16 dB closer to exact mode (32
  against 15 dB). If a float16 pass ever produces a value that is not finite, the call raises instead of returning it.
- **Decoder**: against the float32 PyTorch decoder, the default decoder is at 41 dB, the TensorRT float16 engine at
  32 dB, PyTorch in float16 at 38 dB.
- **Diarizer in float32**: the float16 engine is 3 to 15 ms faster and gave the same activities on all 12 inputs,
  but its probabilities differ by up to 0.01, and in the streaming pass 0.015 % of the frames changed side of 0.5
  (the detected channels stayed the same). It is an option, not the default.
- **Padding**: with the conditioner in float32, inputs whose shape is padded to a bucket agree with the public
  implementation as closely as the others (latents at 115 to 123 dB).

## First calls

- Loading takes about 20 s. The diarizer's TensorRT engine (and the decoder's, if chosen) is built on first use,
  once per GPU model and TensorRT version, and cached under `~/.cache/mtsidon_fast` (`MTSIDON_FAST_CACHE`).
- The first call compiles the layers: about 23 s, then 1 to 3.5 s for each of the next few shapes, until the
  compiled code covers them. After that a new shape bucket costs less than 0.15 s, once.
- On the 200 utterances above (each a different length) the steady rate was 410 times real time, and 47 with the
  first calls included. `compile=False` skips the compilation, for 1 to 15 ms more per call.
- On those 200 single-speaker utterances the TensorRT decoder was faster than the default one (474 against 410
  times real time), though the default one is faster at every fixed shape from 10 s on. On the two-speaker
  mixtures the default was faster (483 against 425). The cause was not isolated: a cost of the default decoder for
  each new input length is the likely one.

## Limits

- The target-speaker mode of MT-Sidon's public inference, which picks a speaker from an enrollment utterance, is
  not here.
- One input per call: inputs are not batched together.
- The decoder's fixed cost per call (about 1.6 ms) and its cost for each new input length are what is left on
  short inputs. Removing them needs fixed decoder shapes, and padding a latent changes the end of the waveform.
- The automatic mode restores at most four speakers per pass, as the public implementation does. `speakers=N` or a
  given diarization restores more (the model was trained on up to four).
- Everything was measured on one GPU model. The decoder's convolution choices are timed again at each load, so they
  follow the GPU, but the speed-ups will differ.

## Development

```bash
uv sync
uv run pytest                      # tests/test_gpu.py needs a GPU, and MTSIDON_FAST_MODEL for the model test
```

- `tools/reference_dump.py` runs the public implementation (in its own environment) on the inputs of
  `tools/cases.py` and stores every stage. `tools/parity.py` compares this package with the dumps, stage by stage,
  and times it.
- `tools/quality.py`: the word error rates and similarities above. `tools/smoke.py`: the command line, long
  inputs with a given diarization and the download from the Hub, end to end.
- `tools/bench_conditioner.py`, `tools/bench_decoder.py`, `tools/probe_decoder.py`: the conditioner by shape, the
  decoder's backends, and the decoder operation by operation.
- `scripts/`: the same as PBS jobs.

## License

Apache-2.0 for this code. The model weights and the diarizer have their own licenses.
