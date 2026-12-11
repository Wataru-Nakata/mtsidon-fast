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


def _decoder():
    from mtsidon_fast.modules import Decoder, Snake

    torch.manual_seed(0)
    decoder = Decoder(8, 64, rates=(2, 3)).cuda().eval().requires_grad_(False)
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
        conditioner.flops = 0
        replayed = conditioner(features, target, background)
        counted = conditioner.flops
        conditioner.flops = 0
        conditioner.graphs = False
        eager = conditioner(features, target, background)
        assert counted == conditioner.flops  # the same work counted, however the rows are passed
        assert replayed.shape == eager.shape == (rows, frames, 32)
        error = (replayed - eager).abs().max() / eager.abs().max()
        assert error < 1e-3, (rows, frames, float(error))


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
