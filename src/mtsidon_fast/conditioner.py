"""The conditioner pass: input features and one speaker's activities -> that speaker's latents.

Feature projection -> speaker kernels -> the 24 w2v-BERT 2.0 layers -> readout head -> de-normalization, with
the w2v-bert-fast attention and convolution kernels, each layer compiled, the whole pass captured once per input
shape as a CUDA graph and replayed.

Shapes are rounded up to buckets so that a few graphs serve every input: the number of frames to a multiple of
`frame_step` and the number of rows to the next of `row_buckets`. The added frames are masked keys (and the
convolutions are causal), the added rows are dropped, so the valid positions do not change; MT-Sidon's public
implementation never pads, and the two agree to rounding. With graphs=False nothing is padded.

Rows may also differ in length (`lengths`, and `many` for the rows of several inputs): a shorter row is padded
with masked frames like any other, so each row's result is the one of that row alone.
"""

from __future__ import annotations

import collections
import math

import torch
from torch import Tensor, nn

from .flops import conditioner_flops, weights_per_frame


class Conditioner:
    """conditioner(features [R, T, 160], target [R, T], background [R, T]) -> raw latents [R, T, D] (float32).

    model: a Hugging Face Wav2Vec2BertModel with MT-Sidon's weights; kernels, readout: mtsidon_fast.modules;
    mean, var: the latent statistics. dtype: the precision of the pass (the result is float32). graphs=False runs
    each call eagerly at its own shape; compile=False leaves the layers uncompiled. A shape (rows bucket, frames
    rounded up to `frame_step`) is captured as a CUDA graph at its `capture_after`-th pass and replayed from
    then on; the passes before run the same padded pass without a graph, since a capture costs many passes and
    a corpus has shapes that come once. At most `max_graphs` graphs keep their tensors. Rows are passed
    `rows_for(frames)` at a time: for sequences of more than `long_frames` frames at most `long_rows` (the
    attention's memory grows with rows * frames^2), for shorter ones at least 8 and as many as hold
    `row_frames` frames in all.

    A row count between two buckets is padded to the next bucket or passed as several passes, whichever costs
    less by `_cost`: a pass of n = rows * frames row-frames takes about 2.2 ms + 2.7 us n while it is small and
    3.8 us n once it fills the GPU (n above 2,000), measured on an H200 from 150 to 1,500 frames and 1 to 64
    rows. In row-frames that is max(pass_frames + pass_slope * n, n). So 7 rows of 30 s are passed as 4, 2 and 1
    (44 ms, against 47 ms padded to 8), and 7 rows of 10 s as one pass of 8 (15.4 against 16.0 ms)."""

    def __init__(self, model: nn.Module, kernels: nn.Module, readout: nn.Module, mean: Tensor, var: Tensor, *,
                 dtype: torch.dtype = torch.float16, device: torch.device | str = "cuda", graphs: bool = True,
                 compile: bool = True, fast_kernels: bool = True, frame_step: int = 25,
                 row_buckets=(1, 2, 4, 8, 16, 32, 64), long_frames: int = 1500, long_rows: int = 4,
                 row_frames: int = 12000, max_graphs: int = 256, capture_after: int = 2, pass_frames: float = 580.0,
                 pass_slope: float = 0.71):
        self.device = torch.device(device)
        self.dtype = dtype
        model = model.eval().requires_grad_(False)
        model.config.layerdrop = 0.0
        config = model.config
        # for utilization figures (flops.py): the work of a pass, and what the calls so far have done
        self.work = (weights_per_frame(model, kernels, readout), config.num_hidden_layers, config.hidden_size,
                     config.left_max_position_embeddings + config.right_max_position_embeddings + 1)
        self.flops = 0
        if fast_kernels:
            import w2vbert_fast

            w2vbert_fast.optimize(model)
            self.model = w2vbert_fast.optimize(model.to(self.device, dtype), compile=compile)
        else:
            self.model = model.to(self.device, dtype)
        self.kernels = kernels.eval().requires_grad_(False).to(self.device, dtype)
        self.readout = readout.eval().requires_grad_(False).to(self.device, dtype)
        self.mean = mean.to(self.device, torch.float32)
        self.std = torch.sqrt(var.to(self.device, torch.float32) + 1e-5)
        self.graphs = graphs
        self.frame_step = frame_step
        self.row_buckets = sorted(set(row_buckets))
        self.long_frames, self.long_rows = long_frames, long_rows
        self.max_graphs = max_graphs
        self.capture_after = capture_after
        self._seen: dict = {}
        self.row_frames, self.pass_frames, self.pass_slope = row_frames, pass_frames, pass_slope
        self._plans: dict = {}
        self.width = self.model.config.feature_projection_input_dim
        self._graphs: collections.OrderedDict = collections.OrderedDict()
        self._retired: list = []
        self._pool = None

    def rows_for(self, frames: int) -> int:
        """The most rows of `frames` frames passed at once: a bucket."""
        most = self.long_rows if frames > self.long_frames else max(8, self.row_frames // max(frames, 1))
        return max([size for size in self.row_buckets if size <= most] or self.row_buckets[:1])

    def _cost(self, parts: list[int], frames: int) -> float:
        """What passes of these row counts cost, in row-frames of a large pass."""
        total = 0.0
        for part in parts:
            n = next(size for size in self.row_buckets if size >= part) * frames
            total += max(self.pass_frames + self.pass_slope * n, n)
        return total

    def _parts(self, rows: int, frames: int) -> list[int]:
        """Row counts of the passes for `rows` rows of `frames` frames (at most a bucket's worth): one pass padded
        to the next bucket, or the bucket below and the rest, whichever is cheaper."""
        key = (rows, frames, self.pass_frames, self.pass_slope)
        if key not in self._plans:
            bucket = next(size for size in self.row_buckets if size >= rows)
            if bucket == rows:
                self._plans[key] = [rows]
            else:
                split = [max(size for size in self.row_buckets if size <= rows)]
                split += self._parts(rows - split[0], frames)
                self._plans[key] = [rows] if self._cost([rows], frames) <= self._cost(split, frames) else split
        return self._plans[key]

    @staticmethod
    def grid(frames: int) -> int:
        """The padded length of a pass over rows of different lengths, the longest of `frames` frames: coarser
        for longer rows, so that batches of varied inputs meet a limited number of shapes."""
        step = 25 if frames <= 800 else 50 if frames <= 1600 else 100
        return step * math.ceil(frames / step)

    def _padded(self, longest: int, shortest: int) -> int:
        """The length of a pass over rows of these lengths: rows of one length (one input's speakers) pass as
        a single call passes them."""
        return self._bucket(1, longest)[1] if longest == shortest else self.grid(longest)

    def _encode(self, hidden: Tensor, mask: Tensor | None) -> Tensor:
        """The encoder layers on [R, T, H]; mask [R, T] (1 for valid frames, the padding at the end) or None.

        The loop of the Hugging Face encoder's forward, written out so that the layers always get the same kind of
        mask: recent transformers versions drop a mask without padding after looking at its values, which would
        compile and capture a pass that ignores the mask a later replay fills in."""
        encoder = self.model.encoder
        attention = None
        if mask is not None:
            hidden = hidden.masked_fill(~mask.bool().unsqueeze(-1), 0.0)
            # additive key-padding mask [R, 1, T, T], expanded from [R, 1, 1, T]: 0 for valid keys, the minimum else
            attention = (1.0 - mask[:, None, None, :].to(hidden.dtype)) * torch.finfo(hidden.dtype).min
            attention = attention.expand(-1, 1, mask.size(1), -1)
        positions = getattr(encoder, "embed_positions", None)
        relative = positions(hidden) if positions is not None else None
        for layer in encoder.layers:
            out = layer(hidden, attention_mask=attention, relative_position_embeddings=relative,
                        conv_attention_mask=mask)
            hidden = out[0] if isinstance(out, tuple) else out
        return hidden

    def _forward(self, features: Tensor, target: Tensor, background: Tensor, mask: Tensor | None) -> Tensor:
        hidden, _ = self.model.feature_projection(features.to(self.dtype))
        hidden = self.kernels(hidden, target, background)
        return self.readout(self._encode(hidden, mask)).float() * self.std + self.mean

    def _bucket(self, rows: int, frames: int) -> tuple[int, int]:
        bucket = next(size for size in self.row_buckets if size >= rows)
        return bucket, self.frame_step * math.ceil(frames / self.frame_step)

    def _buffers(self, rows: int, frames: int):
        return (torch.zeros(rows, frames, self.width, device=self.device),
                torch.zeros(rows, frames, device=self.device), torch.zeros(rows, frames, device=self.device),
                torch.ones(rows, frames, device=self.device, dtype=torch.long))

    def _entry(self, rows: int, frames: int):
        key = (rows, frames)
        if key in self._graphs:
            self._graphs.move_to_end(key)
            return self._graphs[key]
        buffers = self._buffers(rows, frames)
        current = torch.cuda.current_stream(self.device)
        side = torch.cuda.Stream(self.device)
        side.wait_stream(current)
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(2):  # compilation and kernel autotuning happen here, not under capture
                self._forward(*buffers)
        current.wait_stream(side)
        torch.cuda.synchronize(self.device)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, pool=self._pool):
            output = self._forward(*buffers)
        self._graphs[key] = (graph, buffers, output)
        while len(self._graphs) > self.max_graphs:
            # The least recently used graph gives up its tensors, but the graph object stays until the model
            # goes: after a graph was destroyed, replays of other graphs failed (CUDA launch failure in
            # cuGraphLaunch, torch 2.14 with CUDA 13; never seen while every graph was kept).
            self._retired.append(self._graphs.popitem(last=False)[1][0])
        return self._graphs[key]

    @torch.no_grad()
    def __call__(self, features: Tensor, target: Tensor, background: Tensor, copy: bool = True,
                 lengths=None) -> Tensor:
        """features [R, T, width], activities [R, T] -> raw latents [R, T, D]. lengths: the valid frames of each
        row (a sequence of R integers), when rows are padded to T: the frames beyond them are masked, and the
        result there is not meaningful."""
        rows, frames, _ = features.shape
        if target.shape != (rows, frames) or background.shape != (rows, frames):
            raise ValueError("activities must be [rows, frames] on the features' frames")
        if lengths is not None:
            lengths = [int(n) for n in lengths]
        most = self.rows_for(frames)
        parts, rest = [most] * (rows // most), rows % most
        if rest:
            parts += self._parts(rest, frames) if self.graphs else [rest]
        if len(parts) > 1:
            bounds = [(sum(parts[:i]), sum(parts[:i + 1])) for i in range(len(parts))]
            return torch.cat([self(features[a:b], target[a:b], background[a:b],
                                   lengths=None if lengths is None else lengths[a:b]) for a, b in bounds])
        self.flops += conditioner_flops(*self.work, rows, frames) if lengths is None else \
            sum(conditioner_flops(*self.work, 1, n) for n in lengths)
        valid = None
        if lengths is not None:
            valid = (torch.arange(frames, device=self.device)[None, :]
                     < torch.tensor(lengths, device=self.device)[:, None]).long()
        if not self.graphs:
            return self._forward(features, target, background, valid)
        bucket, padded = self._bucket(rows, frames)
        if (bucket, padded) not in self._graphs:
            seen = self._seen[bucket, padded] = self._seen.get((bucket, padded), 0) + 1
            if seen < self.capture_after:  # a shape that may never come back: the same pass, not captured
                buffers = self._buffers(bucket, padded)
                buffers[0][:rows, :frames].copy_(features)
                buffers[1][:rows, :frames].copy_(target)
                buffers[2][:rows, :frames].copy_(background)
                buffers[3][:rows, frames:].zero_()
                if valid is not None:
                    buffers[3][:rows, :frames].copy_(valid)
                return self._forward(*buffers)[:rows, :frames]
            del self._seen[bucket, padded]
        graph, buffers, output = self._entry(bucket, padded)
        static_features, static_target, static_background, mask = buffers
        static_features[:rows, :frames].copy_(features)
        static_target[:rows, :frames].copy_(target)
        static_background[:rows, :frames].copy_(background)
        if padded > frames:
            static_features[:rows, frames:].zero_()
            static_target[:rows, frames:].zero_()
            static_background[:rows, frames:].zero_()
        if bucket > rows:
            static_features[rows:].zero_()
            static_target[rows:].zero_()
            static_background[rows:].zero_()
        mask.fill_(1)  # unused rows: whole sequences, so that no row has an empty key set
        mask[:rows, frames:].zero_()
        if valid is not None:
            mask[:rows, :frames].copy_(valid)
        graph.replay()
        output = output[:rows, :frames]
        return output.clone() if copy else output

    @torch.no_grad()
    def many(self, features: list[Tensor], rows: list[tuple[int, Tensor, Tensor]]) -> list[Tensor]:
        """The rows of several inputs. features: per input [T, width]; rows: (input, target [T], background [T]),
        T that input's frames -> per row, raw latents [T, D]. Rows are taken longest first and cut into passes,
        each padded to `grid` of its longest row and its shorter rows masked: the cut with the least `_cost`."""
        order = sorted(range(len(rows)), key=lambda r: -features[rows[r][0]].size(0))
        sizes = [features[rows[r][0]].size(0) for r in order]
        best, cut = [0.0] + [math.inf] * len(order), [0] * (len(order) + 1)
        for stop in range(1, len(order) + 1):
            for start in range(stop - 1, -1, -1):
                padded = self._padded(sizes[start], sizes[stop - 1])
                if stop - start > self.rows_for(padded):
                    break
                cost = best[start] + self._cost(self._parts(stop - start, padded), padded)
                if cost < best[stop]:
                    best[stop], cut[stop] = cost, start
        bounds, stop = [], len(order)
        while stop:
            bounds.append((cut[stop], stop))
            stop = cut[stop]
        out: list = [None] * len(rows)
        for start, stop in reversed(bounds):
            batch, lengths = order[start:stop], sizes[start:stop]
            padded = self._padded(lengths[0], lengths[-1])
            x = torch.zeros(len(batch), padded, self.width, device=self.device)
            target = torch.zeros(len(batch), padded, device=self.device)
            background = torch.zeros(len(batch), padded, device=self.device)
            for i, r in enumerate(batch):
                source, t, b = rows[r]
                x[i, :lengths[i]], target[i, :lengths[i]], background[i, :lengths[i]] = features[source], t, b
            latents = self(x, target, background, lengths=lengths)
            for i, r in enumerate(batch):
                out[r] = latents[i, :lengths[i]]
        return out
