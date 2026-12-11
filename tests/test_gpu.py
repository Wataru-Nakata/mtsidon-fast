"""Tests that need a GPU; the ones on the released model also need MTSIDON_FAST_MODEL (a directory or a repo id)."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def exact_float32():
    """cuDNN and cuBLAS round float32 products to TF32 by default: two orders of operations then differ by 1e-3."""
    flags = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags


def _decoder(rates=(2, 3)):
    from mtsidon_fast.modules import Decoder, Snake

    torch.manual_seed(0)
    decoder = Decoder(8, 64, rates=rates).cuda().eval().requires_grad_(False)
    for module in decoder.modules():
        if isinstance(module, Snake):
            module.alpha.data = torch.empty_like(module.alpha).uniform_(0.3, 3.0)
    return decoder


def test_snake_kernel():
    from mtsidon_fast.fused import snake

    torch.manual_seed(0)
    for channels, length in ((96, 1000), (32, 7), (1536, 33)):
        x = torch.randn(3, channels, 1, length, device="cuda").contiguous(memory_format=torch.channels_last)
        alpha = torch.empty(channels, device="cuda").uniform_(0.3, 3.0)
        recip = (alpha + 1e-9).reciprocal()
        reference = x + recip[None, :, None, None] * torch.sin(alpha[None, :, None, None] * x).pow(2)
        out = snake(x, alpha, recip, torch.empty_like(x))
        scale = reference.abs().max()
        assert (out - reference).abs().max() < 1e-5 * scale
        assert (snake(x.clone(memory_format=torch.channels_last), alpha, recip) - reference).abs().max() < 1e-5 * scale
        half = snake(x.half(), alpha, recip)  # float16 storage, float32 arithmetic
        assert (half.float() - reference).abs().max() < 1e-2 * scale
        lengths = torch.tensor([length, length // 2, 0], dtype=torch.int32, device="cuda")
        masked = reference * (torch.arange(length, device="cuda")[None, :] < lengths[:, None])[:, None, None, :]
        assert (snake(x, alpha, recip, torch.empty_like(x), lengths) - masked).abs().max() < 1e-5 * scale


@pytest.mark.parametrize("frames", [1, 37, 120])
def test_fused_decoder(frames):
    from mtsidon_fast.fused import FusedDecoder

    decoder = _decoder()
    z = torch.randn(2, 8, frames, device="cuda")
    reference = decoder(z)
    out = FusedDecoder(decoder, torch.float32)(z)
    assert out.dtype == torch.float32
    assert out.shape == reference.shape
    assert (out - reference).abs().max() < 1e-4
    half = FusedDecoder(decoder, torch.float16)(z).float()
    assert (half - reference).abs().max() < 5e-2


def test_fused_decoder_with_engines():
    from mtsidon_fast.fused import FusedDecoder
    from mtsidon_fast.trtconv import TrtConv

    decoder = _decoder()
    module = FusedDecoder(decoder, torch.float16, engines=(2, 64), engine_blocks=(1,))  # the second of two blocks
    assert not isinstance(module.ups[0], TrtConv) and isinstance(module.ups[1], TrtConv)
    assert sum(isinstance(conv, TrtConv) for conv in module.convs) == 3
    for rows, frames in ((2, 37), (1, 64), (3, 37), (1, 100)):  # the last two are outside the engines' profile
        z = torch.randn(rows, 8, frames, device="cuda")
        reference = decoder(z)
        out = module(z).float()
        assert out.shape == reference.shape
        assert (out - reference).abs().max() < 5e-2


@pytest.mark.parametrize("dtype, engines", [(torch.float32, None), (torch.float16, None), (torch.float16, (4, 64))])
def test_fused_decoder_on_rows_of_different_lengths(dtype, engines):
    """Rows padded with zeros and given their lengths: each row's samples are those of the row decoded alone."""
    from mtsidon_fast.fused import FusedDecoder

    decoder = _decoder()
    module = FusedDecoder(decoder, dtype, engines=engines, engine_blocks=(1,) if engines else None)
    lengths = [40, 23, 5, 1]
    z = torch.zeros(len(lengths), 8, max(lengths), device="cuda")
    for row, length in enumerate(lengths):
        z[row, :, :length] = torch.randn(8, length, device="cuda")
    out = module(z.to(dtype), torch.tensor(lengths, device="cuda")).float()
    for row, length in enumerate(lengths):
        reference = decoder(z[row:row + 1, :, :length])
        samples = reference.size(-1)
        assert samples == module.samples_of(length)
        assert (out[row, :, :samples] - reference[0]).abs().max() < (1e-4 if dtype == torch.float32 else 5e-2)
    if dtype == torch.float32:  # and padding without lengths is not the same thing: the test above tests something
        assert (module(z)[1, :, :module.samples_of(23)] - decoder(z[1:2, :, :23])[0]).abs().max() > 1e-3


@pytest.mark.parametrize("backend", ["fused", "torch"])
def test_decoding_latents_of_different_lengths(backend):
    """WaveDecoder.many: what a call on each latent alone gives, across pieces and paddings."""
    from mtsidon_fast.decoder import WaveDecoder

    decoder = WaveDecoder(_decoder(rates=(8, 5, 4, 3)), backend=backend, dtype="float32", chunk=24, context=16,
                          budget=200, engines=False)  # 480 samples per frame, as the released decoder
    torch.manual_seed(1)
    latents = [torch.randn(frames, 8, device="cuda") for frames in (90, 61, 61, 24, 7, 57, 1)]
    for wave, latent in zip(decoder.many(latents), latents):
        reference = decoder(latent[None])[0]
        assert wave.shape == reference.shape
        assert (wave - reference).abs().max() < 1e-4


MODEL = os.environ.get("MTSIDON_FAST_MODEL")


@pytest.mark.skipif(not MODEL, reason="needs MTSIDON_FAST_MODEL")
def test_graph_replay_on_padded_shapes():
    """A replayed graph pads rows and frames to its bucket: the valid positions must not change."""
    from mtsidon_fast import MTSidon

    m = MTSidon.from_pretrained(MODEL, diarizer=None, dtype="float32", decoder_backend="torch", compile=False)
    conditioner = m.conditioner
    generator = torch.Generator(device="cuda").manual_seed(0)
    for rows, frames in ((3, 333), (1, 61), (2, 1501), (3, 801)):  # the last: passed as 2 rows and 1
        features = torch.randn(rows, frames, conditioner.width, device="cuda", generator=generator)
        target = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
        background = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
        conditioner.graphs = True
        assert conditioner._bucket(rows, frames) != (rows, frames)
        passes = []
        for _ in range(3):  # the padded pass without a graph, the capture, a replay
            conditioner.flops = 0
            passes.append(conditioner(features, target, background))
            counted = conditioner.flops
        assert conditioner._graphs and not conditioner._seen
        conditioner.flops = 0
        conditioner.graphs = False
        eager = conditioner(features, target, background)
        assert counted == conditioner.flops  # the same work counted, however the rows are passed
        for replayed in passes:
            assert replayed.shape == eager.shape == (rows, frames, 32)
            error = (replayed - eager).abs().max() / eager.abs().max()
            assert error < 1e-3, (rows, frames, float(error))
        assert (passes[0] - passes[2]).abs().max() / eager.abs().max() < 1e-5  # the same pass, captured or not


@pytest.mark.skipif(not MODEL, reason="needs MTSIDON_FAST_MODEL")
def test_rows_of_different_lengths_through_the_model():
    """The rows of several inputs in padded passes, and restore_batch: what each input gives alone."""
    from mtsidon_fast import MTSidon

    m = MTSidon.from_pretrained(MODEL, diarizer=None, dtype="float32", decoder_backend="fused",
                                decoder_dtype="float32", compile=False)
    conditioner = m.conditioner
    generator = torch.Generator(device="cuda").manual_seed(0)
    frames = (400, 263, 90, 37)
    features = [torch.randn(n, conditioner.width, device="cuda", generator=generator) for n in frames]
    rows = [(i, (torch.rand(features[i].size(0), device="cuda", generator=generator) > 0.5).float(),
             (torch.rand(features[i].size(0), device="cuda", generator=generator) > 0.5).float())
            for i in (0, 0, 1, 2, 3, 3, 3)]
    conditioner.flops = 0
    together = conditioner.many(features, rows)
    counted, conditioner.flops = conditioner.flops, 0
    conditioner.graphs = False
    for latent, (i, target, background) in zip(together, rows):
        alone = conditioner(features[i][None], target[None], background[None])[0]
        assert latent.shape == alone.shape
        assert (latent - alone).abs().max() / alone.abs().max() < 1e-3, (i, latent.shape)
    assert counted == conditioner.flops
    conditioner.graphs = True

    waves = [0.1 * torch.randn(n, device="cuda", generator=generator) for n in (48000, 31234, 9000, 100000)]
    activities = [(torch.rand(k, 50, device="cuda", generator=generator) > 0.4).float() for k in (2, 1, 3, 5)]
    batch = m.restore_batch(waves, 24000, activities, frame_seconds=0.1)
    for wave, activity, result in zip(waves, activities, batch):
        alone = m.restore(wave, 24000, activity, frame_seconds=0.1)
        assert result.tracks.shape == alone.tracks.shape
        assert (result.activities == alone.activities).all()
        assert (result.tracks - alone.tracks).abs().max() < 1e-2 * alone.tracks.abs().max()


@pytest.mark.parametrize("length", [45, 46, 1000])
def test_phased_convolution(length):
    from mtsidon_fast.fused import Phased, _Last

    torch.manual_seed(0)
    conv = torch.nn.Conv2d(16, 24, (1, 7), dilation=(1, 9), padding=(0, 27)).cuda().to(memory_format=torch.channels_last)
    x = torch.randn(3, 16, 1, length, device="cuda").contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        reference, out = conv(x), Phased(conv)(x)
        assert out.shape == reference.shape and out.is_contiguous(memory_format=torch.channels_last)
        assert (out - reference).abs().max() < 1e-5
        last = torch.nn.Conv2d(16, 1, (1, 7), padding=(0, 3)).cuda().to(memory_format=torch.channels_last)
        assert (_Last(last)(x) - last(x)).abs().max() < 1e-5


AMI = os.environ.get("MTSIDON_FAST_AMI")


@pytest.mark.skipif(not (MODEL and AMI), reason="needs MTSIDON_FAST_MODEL and MTSIDON_FAST_AMI")
def test_streaming_diarizer_gets_the_resampled_waveform():
    """Long recordings of different content, one after the other: the streaming pass must see each one's own
    16 kHz waveform. It runs on a CUDA stream of its own, and once read the buffer before the resampling had
    written it; calls that repeat one input cannot show that, since the buffer then still holds the same audio."""
    import soundfile as sf

    from mtsidon_fast import MTSidon
    from mtsidon_fast.audio import FEATURE_RATE, SR, prepare, resample, scale_peak

    wave, rate = sf.read(os.path.join(AMI, "ES2004a.Mix-Headset.wav"), dtype="float32", always_2d=True)
    meeting = torch.from_numpy(wave.mean(1))
    half = meeting.numel() // 2
    m = MTSidon.from_pretrained(MODEL, diarizer=os.environ.get("MTSIDON_FAST_DIARIZER", "nvidia/Nemotron-3-Diarization"))
    d = m.diarizer
    for recording in (meeting.repeat(2), torch.cat([meeting[half:], meeting[:half]]).repeat(2), meeting.repeat(2)):
        prepared = prepare(recording, rate, m.device)
        prepared = prepared[:prepared.numel() // 480 * 480]
        got = d.streaming(prepared)
        wave16 = scale_peak(resample(prepared.float(), SR, FEATURE_RATE))
        torch.cuda.synchronize()
        reference = torch.from_numpy(d._streamer().probabilities(wave16.cpu())).to(got.device)
        assert float((got - reference).abs().max()) < 1e-3
