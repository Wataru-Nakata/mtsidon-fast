"""Speaker activities: the target speaker's and the other speakers', at the model's 20 ms frames.

The model restores one speaker per row from the mixture and two activity tracks in [0, 1]: the target's and the
maximum over every other speaker (the background). With the built-in diarizer the activities are its probabilities
(eight channels at 10 ms, averaged in pairs to 20 ms); they can also be given by the caller, as an array or as
segments.

at_frames, top_activity and detected_activity follow MT-Sidon's public implementation
(https://github.com/sarulab-speech/Sidon, src/sidon/model/mtsidon/speaker_kernel.py, MIT licence).
"""

from __future__ import annotations

import torch
from torch import Tensor

from .audio import HOP, SR

MIN_SPEECH_S = 1.0  # a diarizer channel with this much speech above 0.5 is a detected speaker
MAX_SPEAKERS = 4  # the most speakers of a training mixture: speakers restored per window when not told otherwise


def union(activities: Tensor, dim: int) -> Tensor:
    """Several speakers' activities -> the activity of any of them: their maximum (zero for no speaker)."""
    return activities.amax(dim) if activities.size(dim) else activities.sum(dim)


def fit_frames(activity: Tensor, frames: int) -> Tensor:
    """[..., t] -> [..., frames]: cropped, or padded with its last value."""
    if activity.size(-1) >= frames:
        return activity[..., :frames]
    return torch.cat((activity, activity[..., -1:].expand(*activity.shape[:-1], frames - activity.size(-1))), -1)


def at_frames(probabilities: Tensor) -> Tensor:
    """[t10, n] diarizer probabilities at 10 ms -> [n, t20], averaged in pairs to 20 ms."""
    t, n = probabilities.shape
    pairs = probabilities[:t // 2 * 2].reshape(t // 2, 2, n).mean(1) if t >= 2 else probabilities
    return pairs.transpose(0, 1)


def _onset(pairs: Tensor) -> Tensor:
    """[..., t20] -> [...]: the first frame above 0.5 (t20 for a channel that never is)."""
    return torch.where(pairs > 0.5, torch.arange(pairs.size(-1), device=pairs.device), pairs.size(-1)).amin(-1)


def backgrounds(target: Tensor, others: Tensor | None = None) -> Tensor:
    """[K, T] activities of the speakers to restore -> [K, T]: for each, the maximum over the other K - 1 and over
    `others` [M, T], speakers that are present but not restored."""
    rows = []
    for k in range(target.size(0)):
        rest = torch.cat((target[:k], target[k + 1:]) if others is None else (target[:k], target[k + 1:], others))
        rows.append(union(rest, 0) if rest.numel() else torch.zeros_like(target[k]))
    return torch.stack(rows) if rows else target


def top_activity(probabilities: Tensor, speakers: int, frames: int) -> tuple[Tensor, Tensor, Tensor]:
    """A known speaker count: [t10, n] diarizer probabilities -> (target [speakers, frames], background
    [speakers, frames], the chosen channels) for the `speakers` channels with the most activity, in order of their
    first frame above 0.5. A speaker's background is the maximum over every other channel."""
    pairs = at_frames(probabilities)  # [n, t20]
    chosen = pairs.sum(-1).topk(min(speakers, pairs.size(0))).indices
    chosen = chosen[_onset(pairs)[chosen].argsort()]
    rest = torch.ones(pairs.size(0), dtype=torch.bool, device=pairs.device)
    rest[chosen] = False
    target = pairs[chosen]
    background = backgrounds(target, union(pairs * rest[:, None], 0)[None])
    return fit_frames(target, frames), fit_frames(background, frames), chosen


def detected_activity(probabilities: Tensor, frames: int, min_speech_s: float = MIN_SPEECH_S,
                      limit: int = MAX_SPEAKERS) -> tuple[Tensor, Tensor, Tensor]:
    """An unknown speaker count: [t10, n] diarizer probabilities -> (target [K, frames], background [K, frames],
    the K channels), in order of their first frame above 0.5.

    As MT-Sidon's public inference selects them: the channels with at least min_speech_s of frames above 0.5 are
    candidates (the `limit` most active if more), and those among them with strictly more than min_speech_s are
    restored. A speaker's background is the maximum over every other channel, whether restored or not."""
    pairs = at_frames(probabilities)  # [n, t20]
    seconds = (pairs > 0.5).sum(-1).float() * HOP / SR
    found = (seconds >= min_speech_s).nonzero().flatten()
    if found.numel() > limit:
        found = found[pairs[found].sum(-1).topk(limit).indices]
    found = found[_onset(pairs)[found].argsort()]
    if min_speech_s > 0:
        found = found[seconds[found] / (2 * min_speech_s) > 0.5]
    rest = torch.ones(pairs.size(0), dtype=torch.bool, device=pairs.device)
    rest[found] = False
    target = pairs[found]
    background = backgrounds(target, pairs[rest])
    return fit_frames(target, frames), fit_frames(background, frames), found


def most_active(probabilities: Tensor, frames: int) -> tuple[Tensor, Tensor, Tensor]:
    """The diarizer's most active channel, with no minimum of speech: what is restored when nobody is detected."""
    return detected_activity(probabilities, frames, min_speech_s=0.0, limit=1)


def from_segments(segments, frames: int, speakers: list | None = None,
                  device: torch.device | str = "cpu") -> tuple[Tensor, list]:
    """Diarization as segments -> binary activities [K, frames] and the K speaker labels.

    segments: an iterable of (start seconds, end seconds, speaker label). speakers: the labels to keep, in the
    order of the rows (default: every label, in order of first appearance). A 20 ms frame is active when a
    segment of the speaker covers its centre."""
    segments = sorted(((float(a), float(b), s) for a, b, s in segments), key=lambda x: x[0])
    if speakers is None:
        speakers = list(dict.fromkeys(s for _, _, s in segments))
    row = {s: k for k, s in enumerate(speakers)}
    activity = torch.zeros(len(speakers), frames, device=device)
    seconds = HOP / SR
    for start, end, speaker in segments:
        if speaker in row and end > start:
            first = max(0, int(-(-(start / seconds - 0.5) // 1)))  # first frame whose centre is at or after start
            last = min(frames, int(-(-(end / seconds - 0.5) // 1)))  # first frame whose centre is at or after end
            activity[row[speaker], first:last] = 1.0
    return activity, speakers


def read_rttm(path) -> list[tuple[float, float, str]]:
    """An RTTM file -> [(start, end, speaker)] from its SPEAKER lines."""
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 8 and parts[0] == "SPEAKER":
                start, duration = float(parts[3]), float(parts[4])
                out.append((start, start + duration, parts[7]))
    return out


def to_frames(activities: Tensor, frame_seconds: float, frames: int) -> Tensor:
    """Activities [K, t] at any frame period -> [K, frames] at 20 ms: the value of the given frame that covers
    each 20 ms frame's centre (10 ms frames are averaged in pairs, as the diarizer's are)."""
    activities = activities.float()
    seconds = HOP / SR
    if abs(frame_seconds - seconds) < 1e-9:
        return fit_frames(activities, frames)
    if abs(frame_seconds - seconds / 2) < 1e-9:
        return fit_frames(at_frames(activities.transpose(0, 1)), frames)
    centres = (torch.arange(frames, device=activities.device) + 0.5) * seconds
    index = (centres / frame_seconds).long().clamp(max=activities.size(-1) - 1)
    return activities[:, index]
