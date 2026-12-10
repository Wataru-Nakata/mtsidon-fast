"""Find and read an MT-Sidon release: config.json and model.safetensors, from a directory or the Hugging Face hub.

The diarizer's weights are NVIDIA's and are not part of a release; they are read from the .nemo file of
https://huggingface.co/nvidia/Nemotron-3-Diarization (nemotron_diar_trt.checkpoint).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import Tensor

DEFAULT_REPO = "sarulab-speech/MT-Sidon"
DIARIZER_REPO = "nvidia/Nemotron-3-Diarization"
FILES = ("config.json", "model.safetensors")


def cache_dir() -> Path:
    """Where the TensorRT engines are kept: MTSIDON_FAST_CACHE, else ~/.cache/mtsidon_fast."""
    root = os.environ.get("MTSIDON_FAST_CACHE")
    if root:
        return Path(root)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mtsidon_fast"


def resolve(path_or_repo: str | os.PathLike = DEFAULT_REPO, revision: str | None = None) -> Path:
    """A release directory, or a Hugging Face repo id (downloaded to the hub cache)."""
    path = Path(path_or_repo)
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(str(path_or_repo), revision=revision, allow_patterns=list(FILES)))
    missing = [name for name in FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path} is not an MT-Sidon release: no {', '.join(missing)}")
    return path


def read_config(directory: Path) -> dict:
    config = json.loads((directory / "config.json").read_text())
    if config.get("format") != "mtsidon" or config.get("version") != 1:
        raise ValueError(f"{directory} is not an MT-Sidon release (format {config.get('format')!r}, "
                         f"version {config.get('version')!r})")
    return config["cfg"]


def read_state(directory: Path, prefix: str) -> dict[str, Tensor]:
    """The tensors whose names start with `prefix`, with the prefix removed (the rest of the file is not read)."""
    from safetensors import safe_open

    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as f:
        return {key[len(prefix):]: f.get_tensor(key) for key in f.keys() if key.startswith(prefix)}


def digest(state: dict[str, Tensor]) -> str:
    """A short hash of the tensors' names, shapes and values: the key of an engine built from them."""
    h = hashlib.sha1()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        h.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()[:12]
