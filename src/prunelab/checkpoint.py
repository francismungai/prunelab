"""Atomic file writes and RNG state capture."""
from __future__ import annotations

import io
import json
import os
import random
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch

PathT = Union[str, Path]


def _fsync_dir(d: Path) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(path: PathT, data: bytes) -> None:
    """Write to <path>.tmp, fsync, then os.replace. A crash never leaves a half-written <path>."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def atomic_write_text(path: PathT, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: PathT, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n")


def atomic_torch_save(obj: Any, path: PathT) -> None:
    """torch.save to a temp file, fsync, replace. The previous file stays loadable if this fails midway."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def torch_load(path: PathT, map_location: Any = "cpu") -> Any:
    # Our own files contain python/numpy RNG states, so weights_only must be False.
    return torch.load(path, map_location=map_location, weights_only=False)


def state_dict_bytes(state_dict: dict) -> bytes:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getvalue()


def read_json(path: PathT, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def append_jsonl(path: PathT, obj: Any) -> None:
    """Single-line append (O_APPEND); small lines from several processes do not interleave on Linux."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, default=str) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


# ---------------------------------------------------------------- RNG states

def capture_rng_state() -> dict:
    st = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return st


def restore_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    # RNG states must be CPU ByteTensors; a checkpoint loaded with map_location="cuda" moves them to the GPU
    # (J07 resume on Colab failed with "RNG state must be a torch.ByteTensor"), so bring them back first.
    torch.set_rng_state(st["torch_cpu"].cpu())
    if st.get("torch_cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in st["torch_cuda"]])
        except RuntimeError:
            pass  # different GPU count on resume: best effort


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
