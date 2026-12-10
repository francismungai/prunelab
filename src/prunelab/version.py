"""Code version string: bundled VERSION file (on Kaggle) or git (locally)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent          # src/prunelab
CODE_ROOT = PKG_ROOT.parents[1]                     # repo root (local) or /tmp/code (Kaggle bundle)


def read_version_file(root: Path = CODE_ROOT) -> dict | None:
    p = root / "VERSION"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"commit": p.read_text(encoding="utf-8").strip(), "dirty": False}


def version_string(v: dict) -> str:
    return v["commit"] + ("-dirty" if v.get("dirty") else "")


def git_version(root: Path = CODE_ROOT) -> dict | None:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return None


def get_code_version() -> str:
    env = os.environ.get("PRUNELAB_CODE_VERSION")
    if env:
        return env
    v = read_version_file() or git_version()
    return version_string(v) if v else "unknown"
