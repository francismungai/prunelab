"""Build kaggle/build/code/prunelab_code.tar.gz with src/, jobs/, requirements-kaggle.txt and VERSION.

Refuses to build from a dirty git tree unless --allow-dirty.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from datetime import datetime, timezone

from _common import CODE_BUILD, CODE_DATASET, ENV, ROOT, git_version, version_string

from _common import BUNDLED as INCLUDE
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def _filter(ti: tarfile.TarInfo):
    parts = set(ti.name.replace("\\", "/").split("/"))
    if parts & SKIP_PARTS or ti.name.endswith((".pyc", ".egg-info")) or ".egg-info" in ti.name:
        return None
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mtime = 0  # reproducible-ish archive
    return ti


def build(allow_dirty: bool = False) -> dict:
    v = git_version()
    if v["dirty"] and not allow_dirty:
        raise SystemExit("git tree is dirty: commit first (or pass --allow-dirty, which is logged)")
    if v["dirty"]:
        print(f"WARNING: building from a dirty tree (version {version_string(v)}); not reproducible from a commit")
    v["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    CODE_BUILD.mkdir(parents=True, exist_ok=True)
    out = CODE_BUILD / "prunelab_code.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for item in INCLUDE:
            tar.add(ROOT / item, arcname=item, filter=_filter)
        data = json.dumps(v, indent=2).encode()
        ti = tarfile.TarInfo("VERSION")
        ti.size, ti.mtime = len(data), int(time.time())
        tar.addfile(ti, io.BytesIO(data))
    meta = {"title": ENV["CODE_DATASET_SLUG"], "id": CODE_DATASET, "licenses": [{"name": "CC0-1.0"}],
            "subtitle": "prunelab code bundle (private)"}
    (CODE_BUILD / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (CODE_BUILD.parent / "code_version.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    with tarfile.open(out, "r:gz") as tar:
        names = tar.getnames()
    print(f"built {out.relative_to(ROOT)}: {out.stat().st_size / 1024:.0f} KB, {len(names)} entries, "
          f"version {version_string(v)}")
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-dirty", action="store_true")
    build(ap.parse_args().allow_dirty)
