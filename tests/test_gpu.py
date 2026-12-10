"""Tests that need a GPU; the ones on the released model also need MTSIDON_FAST_MODEL (a directory or a repo id)."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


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
    assert out.shape == reference.shape
    assert (out - reference).abs().max() < 2e-3  # float32 through a different order of operations
    half = FusedDecoder(decoder, torch.float16)(z).float()
    assert (half - reference).abs().max() < 5e-2


MODEL = os.environ.get("MTSIDON_FAST_MODEL")


@pytest.mark.skipif(not MODEL, reason="needs MTSIDON_FAST_MODEL")
def test_graph_replay_on_padded_shapes():
    """A replayed graph pads rows and frames to its bucket: the valid positions must not change."""
    from mtsidon_fast import MTSidon

    m = MTSidon.from_pretrained(MODEL, diarizer=None, dtype="float32", decoder_backend="torch", compile=False)
    conditioner = m.conditioner
    generator = torch.Generator(device="cuda").manual_seed(0)
    for rows, frames in ((3, 333), (1, 61), (2, 1501)):
        features = torch.randn(rows, frames, conditioner.width, device="cuda", generator=generator)
        target = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
        background = (torch.rand(rows, frames, device="cuda", generator=generator) > 0.5).float()
        conditioner.graphs = True
        assert conditioner._bucket(rows, frames) != (rows, frames)
        replayed = conditioner(features, target, background)
        conditioner.graphs = False
        eager = conditioner(features, target, background)
        assert replayed.shape == eager.shape == (rows, frames, 32)
        error = (replayed - eager).abs().max() / eager.abs().max()
        assert error < 1e-3, (rows, frames, float(error))
