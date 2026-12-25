"""Unit tests that need no model: the front end's shapes, the activity rules, weight-norm folding, chunked decoding."""

import math

import pytest
import torch

from mtsidon_fast import activity as act
from mtsidon_fast.api import plan_windows
from mtsidon_fast.audio import HOP, frames_of, input_features, prepare, resample, resampled_length
from mtsidon_fast.decoder import WaveDecoder
from mtsidon_fast.modules import Decoder, fold_weight_norm


def test_lengths():
    assert resampled_length(16000, 16000, 24000) == 24000
    assert resampled_length(44100, 44100, 24000) == 24000
    assert resampled_length(100001, 24000, 16000) == math.ceil(100001 * 2 / 3)
    assert frames_of(30 * 24000) == 1500 and frames_of(120 * 24000) == 6000
    assert frames_of(100) == 1  # a very short input is padded to one frame pair


def test_prepare_and_features():
    torch.manual_seed(0)
    stereo = torch.randn(2, 16000) * 0.1
    wave = prepare(stereo, 16000)
    assert wave.shape == (24000,) and wave.abs().max() <= 0.9 * 1.2  # peak 0.9 before resampling
    assert prepare(torch.zeros(8000), 8000).abs().max() == 0  # silence stays silence
    features = input_features(torch.stack((wave, wave.flip(0))))
    assert features.shape == (2, frames_of(24000), 160) and torch.isfinite(features).all()
    assert torch.allclose(features[0].reshape(-1, 80).mean(0), torch.zeros(80), atol=1e-4)  # normalized per input


def test_resample_tone():
    t = torch.arange(16000) / 16000
    tone = torch.sin(2 * math.pi * 440 * t)
    for double in (False, True):
        out = resample(tone, 16000, 24000, double)
        expected = torch.sin(2 * math.pi * 440 * torch.arange(24000) / 24000)
        assert out.shape == (24000,) and (out - expected)[200:-200].abs().max() < 2e-3


def probabilities(frames10: int, spans: dict[int, tuple[int, int]], value: float = 0.9) -> torch.Tensor:
    p = torch.full((frames10, 8), 0.05)
    for channel, (a, b) in spans.items():
        p[a:b, channel] = value
    return p


def test_detected_activity():
    # channel 5 speaks 3 s from 4 s, channel 2 speaks 2 s from 1 s, channel 7 exactly 1.0 s (not more than 1 s)
    p = probabilities(1000, {5: (400, 700), 2: (100, 300), 7: (800, 900)})
    target, background, channels = act.detected_activity(p, 500)
    assert channels.tolist() == [2, 5]  # in order of arrival
    assert target.shape == (2, 500) and background.shape == (2, 500)
    assert torch.allclose(target[0, 50:150], torch.full((100,), 0.9))
    assert torch.allclose(background[0, 200:350], torch.full((150,), 0.9))  # the other speaker
    assert torch.allclose(background[0, 400:450], torch.full((50,), 0.9))  # a channel that is not restored
    p[900:902, 7] = 0.9  # 1.02 s: now a speaker
    assert act.detected_activity(p, 500)[2].tolist() == [2, 5, 7]
    quiet = probabilities(1000, {3: (0, 40)})
    assert act.detected_activity(quiet, 500)[2].numel() == 0
    assert act.most_active(quiet, 500)[2].tolist() == [3]


def test_detected_limit_and_top():
    spans = {c: (100 * c, 100 * c + 150 + 10 * c) for c in range(6)}
    p = probabilities(1000, spans)
    assert act.detected_activity(p, 500, limit=4)[2].tolist() == [2, 3, 4, 5]  # the four most active, by arrival
    target, background, channels = act.top_activity(p, 6, 500)
    assert channels.tolist() == [0, 1, 2, 3, 4, 5] and target.shape == (6, 500)
    assert act.top_activity(p, 2, 480)[0].shape == (2, 480)  # cropped to the frames asked for


def test_given_activities():
    segments = [(0.0, 1.0, "b"), (0.5, 2.0, "a"), (3.0, 3.03, "b")]
    activity, labels = act.from_segments(segments, 200)
    assert labels == ["b", "a"]
    assert activity[0, :50].all() and not activity[0, 50:150].any() and activity[0, 150:152].sum() == 1
    assert activity[1, 25:100].all() and activity[1].sum() == 75
    only, labels = act.from_segments(segments, 200, speakers=["a"])
    assert labels == ["a"] and torch.equal(only[0], activity[1])
    background = act.backgrounds(activity)
    assert torch.equal(background[0], activity[1]) and torch.equal(background[1], activity[0])
    others = torch.zeros(1, 200)
    others[0, 190:] = 1
    assert act.backgrounds(activity, others)[0, 190:].all()
    assert act.backgrounds(activity[:1])[0].sum() == 0  # one speaker: no background
    ten = torch.rand(2, 400)
    assert torch.allclose(act.to_frames(ten, 0.01, 200), ten.reshape(2, 200, 2).mean(-1))
    assert act.to_frames(activity, 0.02, 220).shape == (2, 220)
    coarse = torch.tensor([[0.0, 1.0]])
    assert act.to_frames(coarse, 2.0, 200)[0].tolist() == [0.0] * 100 + [1.0] * 100


def test_rttm(tmp_path):
    path = tmp_path / "a.rttm"
    path.write_text("SPEAKER rec 1 0.50 1.25 <NA> <NA> spk1 <NA> <NA>\nSPEAKER rec 1 2.00 0.50 <NA> <NA> spk0 <NA> <NA>\n")
    assert act.read_rttm(path) == [(0.5, 1.75, "spk1"), (2.0, 2.5, "spk0")]


def test_plan_windows():
    assert plan_windows(1500) == [0] and plan_windows(900) == [0]
    assert plan_windows(3000) == [0, 1500]
    assert plan_windows(6025) == [0, 1500, 3000, 4500, 4525]


def test_fold_weight_norm():
    torch.manual_seed(0)
    conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(4, 6, 3))
    deconv = torch.nn.utils.weight_norm(torch.nn.ConvTranspose1d(4, 6, 4, stride=2))
    for wrapped, plain in ((conv, torch.nn.Conv1d(4, 6, 3)), (deconv, torch.nn.ConvTranspose1d(4, 6, 4, stride=2))):
        with torch.no_grad():
            wrapped.weight_g.mul_(torch.rand_like(wrapped.weight_g) + 0.5)
        plain.load_state_dict(fold_weight_norm(wrapped.state_dict()))
        x = torch.randn(2, 4, 20)
        assert torch.allclose(wrapped(x), plain(x), atol=1e-6)


@pytest.mark.parametrize("frames", [40, 782, 783, 1700])
def test_chunked_decoding(frames):
    torch.manual_seed(0)
    decoder = Decoder(8, 32)
    with torch.no_grad():
        for p in decoder.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    assert decoder(torch.randn(1, 8, 7)).shape[-1] == decoder.samples_of(7) == 7 * HOP - 13
    latents = torch.randn(2, frames, 8)
    whole = decoder(latents.transpose(1, 2))[:, 0]
    pieces = WaveDecoder(decoder, backend="torch", chunk=750, context=16, max_rows=3)(latents)
    assert pieces.shape == (2, frames * HOP)
    assert torch.allclose(pieces[:, :whole.size(-1)], whole, atol=1e-5)
    assert pieces[:, whole.size(-1):].abs().max() == 0


def test_streaming_cache_option(monkeypatch):
    from types import SimpleNamespace

    from nemotron_diar_trt import checkpoint, config

    from mtsidon_fast.diarizer import Diarizer

    model = SimpleNamespace(frontend=SimpleNamespace(window=torch.empty(0)))
    monkeypatch.setattr(checkpoint, "resolve_nemo", lambda path: path)
    monkeypatch.setattr(checkpoint, "load_model", lambda path, device: model)

    def get(option):
        d = Diarizer("unused", backend="torch", device="cpu", refresh_cache=option)
        assert d._streamer() is d._streamer()
        return d._streamer().streaming

    if hasattr(config.StreamingConfig, "refresh_cache"):
        assert get(None).refresh_cache and get(True).refresh_cache
        assert not get(False).refresh_cache

    # Older pinned versions still support the original cache. An explicit
    # request for refresh must never be silently ignored.
    import dataclasses
    fields = dataclasses.asdict(config.StreamingConfig())
    fields.pop("refresh_cache", None)
    monkeypatch.setattr(config, "StreamingConfig", lambda: SimpleNamespace(**fields))
    with pytest.warns(RuntimeWarning, match="original speaker cache"):
        get(None)
    with pytest.raises(RuntimeError, match="requires nemotron-diar-trt"):
        get(True)
    assert get(False) == SimpleNamespace(**fields)
