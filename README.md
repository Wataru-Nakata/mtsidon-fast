# mtsidon-fast

Fast standalone inference for [MT-Sidon](https://huggingface.co/sarulab-speech/MT-Sidon): from a degraded
monaural recording of one or several speakers to one restored 24 kHz track per speaker.

It runs the released weights, with two ways to say who speaks when:

- `separate(audio)`: the built-in diarizer ([Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization))
  finds the speakers.
- `restore(audio, activities=...)` or `restore(audio, segments=...)`: the diarization is given, as frame-level
  activities or as segments (an RTTM file, for example). The diarizer is not loaded.
- `separate_batch(audios)` and `restore_batch(audios, ...)`: the same for several inputs in one call, which is
  what makes short inputs use the GPU ([Batches](#batches)).

On one NVIDIA H200 it is about 6 to 12 times faster than MT-Sidon's public implementation, and it has an exact mode
that reproduces that implementation to rounding.

<!-- speed table: tools/parity.py, fast mode (scripts/run_final.sh) -->
| input | speakers | public implementation | mtsidon-fast | speed-up | times real time | utilization |
|---|---|---|---|---|---|---|
| 3 s | 1 | 44.8 ms | 7.6 ms | 5.9 | 395 | 4.7 % |
| 10 s | 1 | 65.5 ms | 9.2 ms | 7.1 | 1090 | 13.2 % |
| 30 s | 2 | 302 ms | 30.0 ms | 10.1 | 1000 | 25.3 % |
| 30 s | 6 (`speakers=6`) | 889 ms | 83.0 ms | 10.7 | 361 | 27.4 % |
| 60 s | 2 | 644 ms | 60.6 ms | 10.6 | 990 | 26.5 % |
| 120 s | 4 | 2923 ms | 252 ms | 11.6 | 477 | 28.3 % |
| 300 s (30 s windows) | 4 | 4913 ms | 451 ms | 10.9 | 666 | 24.7 % |

End to end from a waveform on the GPU to the tracks, built-in diarizer included, in steady state (see
[First calls](#first-calls)). Both columns were measured on the same GPU, the public implementation in float32 as
released. The times here are the median of nine calls (the 120 s input: 246 to 257 ms, with medians of 250.6 to
251.9 ms in four processes). The utilization is explained [below](#utilization). Peak GPU memory over these inputs:
3.9 GB (public implementation: 22.1 GB).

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

# 3. several inputs in one call: a list of results, one per input
results = model.separate_batch(["a.wav", "b.wav", "c.wav"])
results = model.separate_batch(waves, 16000, speakers=[2, None, 1])   # a rate for all; a count per input or None
results = model.restore_batch(waves, 16000, activities=[a, b, c], frame_seconds=0.01)
```

```bash
mtsidon-fast meeting.wav --out out/                       # one file per speaker and a JSON summary
mtsidon-fast meeting.wav --out out/ --rttm meeting.rttm
mtsidon-fast meeting.wav --out out/ --activities a.npy --frame-seconds 0.01
mtsidon-fast meeting.wav --out out/ --exact               # float32 PyTorch throughout
```

What the calls do:

- **`separate`**, inputs of at most 120 s: one pass. The detected speakers are the diarizer's channels with more
  than 1 s of activity above 0.5, the four most active if there are more, in order of arrival. If nobody is
  detected the most active channel is restored. With `speakers=N` the N most active channels are restored. These are
  the rules of the public implementation.
- **`separate`**, longer inputs: one streaming diarizer pass over the recording, then 30 s windows, each restoring
  the speakers detected in it. A diarizer channel is meant to name one speaker over the whole recording: the
  streaming pass keeps a cache of each speaker's frames. This was measured on two hours made of one AMI meeting
  repeated, where a channel's activity in each repetition should be its activity in the first. For one meeting
  (7 repetitions, four speakers) every channel overlapped its first repetition by 0.90 to 0.98. For another (9
  repetitions) two channels did by 0.93 to 0.98 and the third by 0.63 to 0.77: the third and fourth channels
  hold 1.4 and 0.5 minutes of speech in the first repetition and about 1.0 and 0.9 in each later one, so part of
  what the fourth channel holds later was on the third at first. From the second repetition on the assignment
  did not change, and no channel took over another's speaker. The two hours took 12.5 and 13.0 s.
- **`restore`**: every given speaker is restored. A speaker's background is the maximum over the other given
  speakers, and over `others=` (speakers that are present but not wanted). Inputs longer than 120 s are restored
  in 30 s windows, a speaker in the windows where it is active.
- **`separate_batch`, `restore_batch`**: each input gets what the single call gives it, by the same rules. The
  inputs of at most 120 s are restored together ([Batches](#batches)); longer ones, and every input in exact
  mode, one at a time.

Both return a `Result` (`tracks`, `sample_rate`, `speakers`, `probabilities`, `activities`, `nobody_detected`).

### Speaker continuity on long recordings

With a compatible `nemotron-diar-trt`, the streaming pass gives recent clear speech extra weight when
all eight speaker channels are represented in the cache. For each such active channel, the strongest
older examples (up to 16 by default) also get a bonus to help with returning speakers. Labels can
still drift at chunk boundaries. The 30 s restoration windows, the single-pass path up to 120 s and the
activities supplied to `restore` are unchanged.

`MTSidon.from_pretrained(..., refresh_cache=True)` requires this feature. The default (`None`) enables
it when available and warns on first streaming use if an older dependency is installed. Pass
`refresh_cache=False` or `--no-refresh-cache` to reproduce the original cache selection used in the
measurements here. Match this setting in both implementations when checking exact mode.

## Batches

A short input leaves most of the GPU idle, and a call has a fixed cost of about 7 ms (the first table: 4.7 % at
3 s). The batch calls restore several inputs together. The diarizer takes 16 inputs to a pass. The rows of all the
inputs, one per speaker, go through the conditioner and the decoder in passes of rows of similar length, the
shorter ones padded and their padding masked. Which rows share a pass is chosen by cost: a pass has a fixed cost,
and padding costs what it adds.

<!-- tools/bench_batch.py (scripts/run_batch.sh bench), with no other job of the same user on the node -->
| speakers per input (`speakers=N`) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| **16 inputs of 3 to 10 s** | | | | | | | | |
| one call per input, ms per input | 9.5 | 11.3 | 14.0 | 15.2 | 19.1 | 21.3 | 23.6 | 25.0 |
| one batch call, ms per input | 5.0 | 7.9 | 10.6 | 13.0 | 16.2 | 18.9 | 21.5 | 24.2 |
| speed-up | 1.90 | 1.43 | 1.32 | 1.17 | 1.18 | 1.13 | 1.10 | 1.04 |
| utilization of the batch call | 14.7 % | 18.8 % | 20.8 % | 22.7 % | 22.9 % | 23.5 % | 24.1 % | 24.5 % |
| **8 inputs of 20 to 30 s** | | | | | | | | |
| one call per input, ms per input | 16.1 | 25.8 | 38.3 | 47.6 | 60.0 | 69.1 | 82.1 | 89.4 |
| one batch call, ms per input | 13.7 | 24.5 | 35.9 | 46.3 | 58.6 | 69.1 | 81.5 | 88.5 |
| speed-up | 1.17 | 1.05 | 1.07 | 1.03 | 1.02 | 1.00 | 1.01 | 1.01 |
| utilization of the batch call | 22.0 % | 24.6 % | 25.2 % | 26.0 % | 25.7 % | 26.2 % | 25.9 % | 27.3 % |

Windows of an AMI meeting, each of a different length, built-in diarizer included, in steady state: the same batch
repeated, the median of the runs. No convolution left its TensorRT engine, and every input got the speakers its
single call gave it.

- **Where the gain is.** With one speaker and 3 to 10 s, per input: the diarizer 2.3 → 0.8 ms, the conditioner
  3.1 → 1.5 ms, the decoder 3.0 → 1.6 ms. The more rows an input has by itself, the less there is to share: from
  about four speakers of 20 to 30 s a single call already fills its passes, and the batch call is the single call
  (1.00 to 1.03). A batch call restores an input of 8000 rows × frames or more (eight speakers of 20 s) on its own,
  since mixing its rows with other inputs' only added padding and masked kernels.
- **Detected speakers.** 16 windows of 3 to 10 s with the speakers the diarizer finds: 5.8 against 9.8 ms per
  input (1.70). 8 windows of 20 to 30 s: 23.9 against 25.2 ms (1.06). 16 inputs of 3 to 30 s with 1 to 8 speakers
  mixed: 33.0 against 33.7 ms (1.02).
- **LibriSpeech**, 64 utterances of 4 to 18 s, one speaker: 9.8 ms per input by single calls, and 6.5, 6.1 and
  5.7 ms at 8, 16 and 64 per call (1.51, 1.62 and 1.74 times; 1300 to 1490 times real time; utilization 15.8, 16.9
  and 18.1 % against 10.4 %).
- **The headline figure does not move.** 120 s and 4 speakers stay at about 28 %: such an input fills the GPU by
  itself, and a batch of them runs one after the other.

**A corpus, from a new process.** The table above is the steady state. A corpus of many lengths also pays for
the shapes it meets: 1000 LibriSpeech utterances of 4 to 18 s (8373 s of audio, one speaker each, speakers
detected), in the corpus's order, engines already built.

<!-- tools/bench_corpus.py (scripts/run_batch.sh corpus), with no other job of the same user on the node -->
| | all 1000 | the first 200 | the last 200, per input |
|---|---|---|---|
| one call per input | 18.1 s | 9.0 s | 10.9 ms |
| 16 per call | 15.3 and 16.7 s (two runs) | 7.5 s | 8.5 ms |
| 64 per call | 15.6 s | 8.8 s | 7.7 ms |
| sorted by length, 16 per call | 14.3 s | 3.7 s | |
| sorted by length, 64 per call | 13.7 s | 3.7 s | |

In the corpus's order about half of the time goes to the first 200 inputs. The batch calls keep meeting new shapes for longer
(49 to 58 graphs after 1000 inputs against 30 for single calls), and a call that meets some took up to 2.2 s,
which is the difference between the two runs at 16 per call. Sorting the corpus by length before cutting it into
batches lowers the total, because neighbours then share shapes and the first calls meet few of them. After 800
inputs the batch calls run at 1000 to 1120 times real time, single calls at 760 to 780.

**Agreement with the single calls.** With the three networks in float32 and without `torch.compile` (graphs,
engines and batching as in the default mode), on 12 inputs of 3 to 30 s: the same speakers, the diarizer's probabilities within 4e-7, and
waveforms at 83 dB or more (a median of 92 to 93 dB). In the default mode a batch result is a median of 35 dB from the
single call's, as far as the default mode is from exact mode: half precision rounds differently in a pass of
another shape. On the 200 utterances and 200 mixtures of [Accuracy](#accuracy), through `separate_batch`: 1.69 % and
2.05 % at 16 per call (one transcript of the 400 differs from the single calls'), 1.69 % and 2.06 % at 64 per call
(none differs), against 1.69 % and 2.06 % by single calls. Similarity is 0.985 and 0.980 in all three.

## Where the time goes, and what removes it

MT-Sidon is three networks: the diarizer, the conditioner (w2v-BERT 2.0's 24 layers with the speaker kernels, one
row per speaker) and the waveform decoder (one row per speaker). In the public implementation the conditioner and
the decoder take about half of the time each.

| stage (ms, best of five) | 3 s, 1 speaker | 30 s, 2 speakers | 120 s, 4 speakers |
|---|---|---|---|
| diarizer: public / here | 8.3 / 2.0 | 9.0 / 2.5 | 21.1 / 4.7 |
| conditioner: public / here | 17.2 / 2.4 | 137 / 11.0 | 1650 / 120 |
| decoder: public / here | 8.6 / 1.5 | 147 / 12.8 | 1233 / 111 |

**Conditioner.** Half precision. [w2v-bert-fast](https://github.com/Wataru-Nakata/w2v-bert-fast)'s fused Triton
kernels for the relative-position attention and the causal depthwise convolution. Each layer compiled with
`torch.compile`. The whole pass (feature projection, speaker kernels, 24 layers, readout) captured once per input
shape as a CUDA graph and replayed. Shapes are rounded up to buckets (25 frames; 1, 2, 4 or 8 rows) and the
padding is masked, so a few graphs serve every input and the valid positions do not change. From 15 s on, a row
count between two buckets is passed as two passes instead (6 rows as 4 and 2: 41.6 against 47.2 ms at 30 s).

**Decoder.** The decoder is a stack of convolutions and Snake activations, `x + sin(αx)² / α`. At 24 kHz a Snake is
several elementwise passes over hundreds of megabytes: in a TensorRT engine of the whole decoder, 23 of 32 ms are
spent in them and 9 ms in the convolutions (4 speakers, 15 s). Here the decoder is taken apart:

- **Snakes: two Triton kernels.** One for a Snake, one for the sum that ends a residual unit together with the
  Snake that follows it. They read each element once and write it once, in place where they can, computing in
  float32 on float16 storage, and index the memory flat (a channel is an offset modulo the channel count): 3.5 TB/s
  where a plain copy moves 4.0. In half precision `sin²` is a polynomial after a range reduction, as exact in
  float32 as the library's sine.
- **Convolutions: one-layer TensorRT engines**, each reading and writing the channels-last tensors of the kernels
  directly (no format conversion). For these shapes TensorRT's half-precision convolutions are faster than cuDNN's
  (the 7-tap convolutions of one decode: 5.6 against 8.6 ms), but they accumulate in half precision, which costs the
  more the wider the layer. So the first block (1536 to 768 channels) stays in cuDNN and the other three use
  engines: see [Accuracy](#accuracy). A shape outside an engine's profile runs in cuDNN.
- **cuDNN, where it is used**: half precision, channels-last, and two of its choices replaced, each where the
  alternative is at least 1.5 times faster when both are timed as the model is loaded. Dilated convolutions, some
  of which cuDNN runs hundreds of times slower than undilated ones in half precision (132 ms against 0.19 ms for
  one of them), are computed as undilated convolutions on a view of the same memory (`mtsidon_fast.fused.Phased`).
  The last convolution gets eight output channels instead of one (0.16 ms against 1.04 ms).
- Long latents are decoded in pieces of 60 s with 16 frames of context, which gives the samples of a single decode.

**Diarizer.** [nemotron-diar-trt](https://github.com/Wataru-Nakata/nemotron-diar-trt)'s TensorRT encoder, in
float16, and its streaming pass for long recordings.

**Results.** The tracks are copied to the CPU through page-locked memory (20 ms less at 120 s and 4 speakers).
`output_device="cuda"` leaves them on the GPU.

What each part buys, end to end, with one part changed at a time:

| configuration (ms) | 3 s, 1 speaker | 30 s, 2 speakers | 120 s, 4 speakers |
|---|---|---|---|
| default | 7.6 | 30.0 | 251 |
| no CUDA graphs (`graphs=False`) | 19.7 | 32.4 | 253 |
| layers not compiled (`compile=False`) | 8.9 | 32.5 | 266 |
| transformers' attention and convolution, not compiled (`fast_kernels=False`) | 9.7 | 84.7 | 1221 |
| conditioner in float32 (`dtype="float32"`) | 16.4 | 156 | 1590 |
| decoder: cuDNN convolutions only (`decoder_options={"engines": False}`) | 7.6 | 36.0 | 291 |
| decoder: engines in all four blocks (`decoder_options={"engine_blocks": (0, 1, 2, 3)}`) | 7.4 | 30.1 | 251 |
| decoder: one TensorRT engine, float16 (`decoder_backend="trt"`) | 7.9 | 48.3 | 395 |
| decoder: PyTorch, float16 | 10.2 | 86.9 | 721 |
| decoder: PyTorch, float32 | 15.1 | 165 | 1369 |
| diarizer: TensorRT float32 (`diarizer_dtype="float32"`) | 10.6 | 35.2 | 268 |
| diarizer: PyTorch (`diarizer_backend="torch"`) | 12.5 | 35.9 | 268 |

The four techniques, where each is used and where it is not:

| technique | used for | measured effect | not used for |
|---|---|---|---|
| Triton kernels | the conditioner's attention and convolution; the decoder's Snakes and sums | conditioner 1101 → 138 ms (120 s, 4 speakers); Snakes 19 → 3.9 ms (15 s, 4 speakers) | the decoder's convolutions: one written in Triton took 1.27 ms where cuDNN takes 0.84 and TensorRT 0.42 (96 channels, 4 × 367,680 samples) |
| CUDA graph replay | the conditioner pass | 19.7 → 7.6 ms end to end at 3 s; nothing from about 30 s on, where the pass is bound by its arithmetic | the decoder: its shapes follow the input length exactly, so they are not bucketed. A graph could remove at most the fixed cost of a decode, about 1.5 ms per call, which matters below about 10 s |
| TensorRT | the diarizer's encoder; the decoder's convolutions, one engine each | diarizer 8.9 → 5.0 ms at 3 s (2.0 ms in float16); decoder 151 → 111 ms (120 s, 4 speakers) | the whole decoder as one engine: 395 ms against 251 ms end to end (120 s, 4 speakers), because an engine runs a Snake as several passes, with format conversions around the convolutions when the Snake is given to it as one layer. The conditioner: not tried, an engine would run the attention as transformers writes it |
| one kernel for a whole pass ("megakernel") | nothing | two were measured. For the conditioner, the ceiling: a replayed pass with almost nothing to compute (0.5 s, one row) takes 2.2 ms, against 10.2 ms launched kernel by kernel. That 2.2 ms is all a single kernel could remove, and only on the shortest inputs. For the decoder, one kernel for everything between two dilated convolutions (Snake, 1-tap convolution on tensor cores, sum, Snake) was built and removed: 0.62 ms at 96 channels and 1.16 ms at 768, against 0.62 and 0.17 ms for the separate passes that are there now | |

## Utilization

The last column of the first table is the model FLOPs utilization: the arithmetic of the two networks' linear
layers, convolutions and attention products (2 operations per multiply-add, valid frames only; the padding, the
context repeated between decoder pieces, the Snakes, the normalizations and the diarizer are not counted) over the
end-to-end time and over 989 TFLOPS, the dense half-precision peak of an H200's tensor cores
([NVIDIA](https://www.nvidia.com/en-us/data-center/h200/): 1,979 with sparsity). `tools/parity.py` reports it for
every input. On 120 s and 4 speakers (7.06 × 10¹³ operations):

| | time | utilization |
|---|---|---|
| before this work (cuDNN decoder, float32 diarizer, tracks copied from pageable memory) | 342 ms | 20.9 % |
| now | 251 ms | 28.4 % |
| conditioner pass alone (4.24 × 10¹³ operations) | 127 ms | 34 % |
| decoder alone (2.82 × 10¹³ operations) | 113 ms | 25 % |

These are medians, and a stage takes the same time alone and inside a call (`tools/probe_stage.py`). The best
runs of the two stages are 116 and 110 ms.

Why it stops there, on this GPU:

- **Matrix products** are 45 ms of the conditioner pass and run at cuBLAS's own rate for these shapes, 593 to 631
  TFLOPS, which is 60 to 64 % of the peak (`tools/bench_matmul.py`). TensorRT's best convolution reaches the same
  rate (636 TFLOPS at 768 channels) and falls to 440 at 96 channels, where the layer is bound by the memory it reads
  and writes.
- **Attention** is 55 ms: 2.3 ms per layer at 4 × 6,000 frames. PyTorch's FlashAttention kernel took 1.5 and 2.0 ms
  in two runs on the same shape *without* the relative-position term this model needs. w2v-bert-fast's decomposition into two
  causal FlashAttention passes and a band was measured too: 165 ms for the pass instead of 122. In the kernel, the
  exponential is 22 % of the time, and a polynomial for it was slower (3.55 against 2.62 ms).
- **The two networks do not overlap.** The conditioner pass and a decode launched at once on two streams take
  248 ms where one after the other takes 246, and a pipeline over the speakers 249 to 252 ms
  (`tools/probe_overlap.py`): each already fills the GPU.
- **What is not arithmetic.** The Snakes and sums of the decoder take about 27 ms, and the normalizations,
  activations and depthwise convolutions of the conditioner about 18 ms. The decoder's kernels move memory at 87 %
  of a copy's rate, and the kernels `torch.compile` generates for the same passes are slower (0.45 and 0.60 ms
  against 0.16 and 0.28 ms at 96 channels). The diarizer and the copies take 9 ms.

So 50 % is out of reach for this model on this GPU, whatever the kernels: if every counted operation ran at the
best rate a library reaches here (about 630 TFLOPS, 64 % of the peak), the arithmetic of the 120 s input would
take 112 ms, and the 54 ms of passes without counted arithmetic make that 166 ms, which is 43 %. The parts as
they are measured in their best runs add up to about 238 ms (matrix products 45, attention 55, the conditioner's
other passes 18, the decoder's convolutions about 84 and its Snakes and sums 27, the diarizer and the copies 9),
which is 30 %, and the median call takes 251 ms. Short inputs are far below that because their time is the fixed
cost of a call (about 7 ms), not arithmetic.

## Accuracy

**Exact mode** (`--exact`, or `dtype="float32", decoder_backend="torch", diarizer_backend="torch", graphs=False,
compile=False, fast_kernels=False`) performs the public implementation's computation. Against that implementation
on 26 cases (3 s to 300 s, 1 to 8 speakers, 16 and 44.1 kHz, detected, counted and given speakers): the same
speakers in the same order, equal activities, the diarizer's probabilities equal (within 2e-4 in the streaming
pass, no frame on the other side of 0.5), latents at 125 to 148 dB, waveforms at 73 to 101 dB.

**Default mode**, against the public implementation on the same inputs: the same speakers and equal activities,
latents at 42 to 59 dB, waveforms at 25 to 39 dB. The decoder turns a latent difference into a waveform difference
about 20 dB larger, so what the difference does to the result was measured on speech: 200 utterances of LibriSpeech
test-clean restored as one speaker, and 200 mixtures of two of them restored as two, transcribed with Whisper
large-v3, speaker similarity by WavLM-SV against the clean utterance.

| | one speaker: WER | similarity | two speakers: WER | similarity |
|---|---|---|---|---|
| clean utterances | 1.55 % | | | |
| exact mode | 1.67 % | 0.985 | 2.00 % | 0.980 |
| default | 1.69 % | 0.985 | 2.06 % | 0.980 |
| default, cuDNN convolutions only in the decoder | 1.69 % | 0.985 | 2.05 % | 0.980 |
| default, engines in all four decoder blocks | 1.69 % | 0.985 | 2.05 % | 0.980 |
| default, one TensorRT engine as decoder | 1.69 % | 0.985 | 2.06 % | 0.980 |
| default, conditioner in bfloat16 | 1.69 % | 0.985 | 2.05 % | 0.980 |
| default, diarizer in float32 | 1.69 % | 0.985 | 2.08 % | 0.980 |

The transcripts of the default mode and of exact mode differ for 1 of the 200 single utterances and 3 of the 200
mixtures (75 against 74 word errors in 4440 words, 183 against 178 in 8880). Exact mode itself gave 74 errors on the
single utterances in two runs and 75 in a third. The median difference between the two modes' waveforms is 32 dB
below the signal.

**A given diarization.** `restore()` with the activities that `separate()` used, on the same two sets: given as
probabilities, 1.69 % and 2.07 %; cut at 0.5, which is what segments or an RTTM file give, 1.71 % and 2.05 %.
Similarity is 0.985 and 0.980 in both. The waveforms are not the ones of `separate()` (a median of 35 dB below the
signal with probabilities, 19 to 23 dB with binary activities), but they are as accurate.

Choices made on these measurements:

- **Conditioner in float16, not bfloat16**: the same speed, and waveforms about 16 dB closer to exact mode (32
  against 15 dB). If a float16 pass ever produces a value that is not finite, the call raises instead of returning it.
- **Decoder convolutions**: against the float32 PyTorch decoder, on one decode, a waveform is at 45 dB with cuDNN
  convolutions only, 44 dB with engines in the last two blocks, 38 dB with engines in the last three (the default)
  and 31 dB with engines in all four. Engines in the first block too would gain under 2 % of the decoder's time and
  cost those 7 dB. On the 400 items above, in one run, the default's transcripts were those of the cuDNN-only
  decoder and its waveforms 53 dB from them, and with engines in all four blocks one transcript changed and the
  waveforms were 33 dB away, as far as the whole default mode is from exact mode. (Between two runs of one
  configuration a transcript can change too, as the table shows.) The one-engine TensorRT decoder is at 32 dB,
  PyTorch in float16 at 38 dB.
- **Diarizer in float16**: 3 ms faster at 3 s and 16 ms at 120 s than the float32 engine. The same activities on
  the 11 inputs of one pass. Its probabilities differ from the public implementation's by up to 0.013 (0.05 in
  the streaming pass, where 0.015 % of the frames change side of 0.5 and the detected channels stay the same).
  `diarizer_dtype="float32"` is the option for probabilities closer to the public implementation's.
- **Padding**: with the conditioner in float32, inputs whose shape is padded to a bucket agree with the public
  implementation as closely as the others (latents at 115 to 123 dB).

## First calls

- Loading takes 10 to 35 s. The TensorRT engines (the diarizer's, and 21 small ones for the decoder's
  convolutions) are built on first use, once per GPU model and TensorRT version, and cached under
  `~/.cache/mtsidon_fast` (`MTSIDON_FAST_CACHE`). Loads that built the decoder's engines took 64 to 75 s.
- The first call compiles the layers: about 23 s, then 1 to 3.5 s for each of the next few shapes, until the
  compiled code covers them. After that a new shape bucket costs less than 0.15 s, once.
- On the 200 utterances above (each a different length) the steady rate was 449 times real time, and 46 with the
  first calls included. On the 200 mixtures: 518 and 206. `compile=False` skips the compilation, for 1 to 15 ms
  more per call.
- The batch calls have more shapes to meet (rows × frames of each pass), so they take longer to reach their
  steady state: see the corpus measurement under [Batches](#batches). The diarizer's engine for several inputs is
  built on the first batch call, once, and a shape's first pass through it costs about 160 ms, against 10 to 20 ms
  afterwards. For that reason its passes use few shapes (2, 4, 8 or 16 rows; 12 lengths).

## Limits

- The target-speaker mode of MT-Sidon's public inference, which picks a speaker from an enrollment utterance, is
  not here.
- A single call uses a few percent of the GPU on a short input (the first table), whatever is done inside it:
  that is what the batch calls are for. They do not help inputs that fill the GPU alone (from about four speakers
  of 20 to 30 s), and inputs longer than 120 s are restored one at a time.
- At most 256 CUDA graphs keep their tensors (`conditioner.max_graphs`; a benchmark of every speaker count held
  135, with 4.9 GB allocated and 7.8 GB reserved). Beyond that the least recently used graph gives up its tensors
  but its graph object is kept until the model goes: after a graph was destroyed, replays of other graphs failed
  (a CUDA launch failure, PyTorch 2.14 with CUDA 13; the cause was not found, and no run that kept the objects
  failed).
- The fixed cost of a call (about 7 ms, of which the diarizer 2 ms and a decode 1.5 ms) is what is left on short
  inputs. Removing the decoder's part needs fixed decoder shapes, and padding a latent changes the end of the
  waveform.
- The automatic mode restores at most four speakers per pass, as the public implementation does. `speakers=N` or a
  given diarization restores more (the model was trained on up to four).
- Everything was measured on one GPU model. The cuDNN choices are timed again at each load, so they follow the
  GPU. The choice of TensorRT over cuDNN for the decoder's convolutions is not: `decoder_options={"engines": False}`
  turns it off.

## Development

```bash
uv sync
uv run pytest                      # tests/test_gpu.py needs a GPU; MTSIDON_FAST_MODEL and MTSIDON_FAST_AMI for the model tests
```

- `tools/reference_dump.py` runs the public implementation (in its own environment) on the inputs of
  `tools/cases.py` and stores every stage. `tools/parity.py` compares this package with the dumps, stage by stage,
  times it and reports the utilization.
- `tools/quality.py`: the word error rates and similarities above (`--batch N`: through the batch calls).
  `tools/smoke.py`: the command line, long inputs with a given diarization and the download from the Hub, end to
  end.
- `tools/bench_batch.py`: the batch calls against the single calls for every speaker count, and with `--check`
  their agreement in float32. `tools/bench_corpus.py`: a corpus in its order, segment by segment.
  `tools/probe_long.py` and `tools/probe_stream.py`: recordings of hours (where each speaker's channel is, and
  the streaming diarizer against a waveform handed over from the CPU). `tools/probe_graph_pool.py`: CUDA graphs
  that share a memory pool, one destroyed.
- `tools/bench_conditioner.py`, `tools/bench_decoder.py`, `tools/bench_matmul.py`, `tools/profile_conditioner.py`:
  the conditioner by shape and by kernel, the decoder's backends, the matrix-product ceiling.
- `tools/probe_*.py`: the measurements behind the choices above (the decoder operation by operation and as whole
  decodes, convolutions as engines, the elementwise kernels, the attention's exponential and its backends, a
  stage alone and inside a call).
- `scripts/`: the same as PBS jobs.

## License

Apache-2.0 for this code. The model weights and the diarizer have their own licenses.
