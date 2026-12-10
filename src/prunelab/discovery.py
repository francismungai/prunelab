"""Input discovery: find previous job outputs anywhere under /kaggle/input via marker files."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import config as C
from .checkpoint import read_json


@dataclass
class RunRecord:
    run_id: str
    path: Path
    status: str            # DONE | PARTIAL (has last.pt, not DONE) | INCOMPLETE (neither)
    epochs_done: int
    has_last: bool
    has_final: bool
    job_id: Optional[str]

    def rank(self) -> tuple:
        return ({"DONE": 2, "PARTIAL": 1}.get(self.status, 0), self.epochs_done)


@dataclass
class InputIndex:
    markers: List[dict] = field(default_factory=list)
    skipped_smoke: List[str] = field(default_factory=list)
    runs: Dict[str, RunRecord] = field(default_factory=dict)
    cells: Dict[str, Path] = field(default_factory=dict)

    def done(self, rid: str) -> bool:
        r = self.runs.get(rid)
        return bool(r and r.status == "DONE")

    def summary(self) -> dict:
        st: Dict[str, int] = {}
        for r in self.runs.values():
            st[r.status] = st.get(r.status, 0) + 1
        return {"job_roots": [m.get("_root") for m in self.markers], "runs": st, "cells": sorted(self.cells),
                "skipped_smoke": self.skipped_smoke}


def scan_job_root(job_root: Path, job_id: Optional[str]) -> tuple[Dict[str, RunRecord], Dict[str, Path]]:
    runs: Dict[str, RunRecord] = {}
    cells: Dict[str, Path] = {}
    rdir = job_root / "runs"
    if rdir.is_dir():
        for d in sorted(rdir.iterdir()):
            if not d.is_dir():
                continue
            has_done = (d / "DONE").is_file() and (d / "final.pt").is_file()
            has_last = (d / "last.pt").is_file()
            st = read_json(d / "status.json", {}) or {}
            status = "DONE" if has_done else ("PARTIAL" if has_last else "INCOMPLETE")
            runs[d.name] = RunRecord(d.name, d, status, int(st.get("epochs_done", 0) or 0), has_last,
                                     (d / "final.pt").is_file(), job_id)
    pdir = job_root / "pruned"
    if pdir.is_dir():
        for d in sorted(pdir.iterdir()):
            if (d / "prune_info.json").is_file():
                cells[d.name] = d
    return runs, cells


def discover_inputs(root: Optional[os.PathLike | str], exclude: Optional[os.PathLike | str] = None) -> InputIndex:
    """Index every job output under `root` (any depth). `exclude` (e.g. the current job's own output folder,
    when it lives inside `root` as on Colab) is skipped."""
    idx = InputIndex()
    if not root or not Path(root).is_dir():
        return idx
    excl = Path(exclude).resolve() if exclude else None
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if d not in ("runs", "pruned")]  # markers sit at job roots
        if excl is not None and Path(dirpath).resolve() == excl:
            dirnames[:] = []
            continue
        if C.MARKER_NAME not in filenames:
            continue
        job_root = Path(dirpath)
        marker = read_json(job_root / C.MARKER_NAME, {}) or {}
        if marker.get("smoke"):
            idx.skipped_smoke.append(str(job_root))
            continue
        marker["_root"] = str(job_root)
        idx.markers.append(marker)
        runs, cells = scan_job_root(job_root, marker.get("job_id"))
        for rid, rec in runs.items():
            cur = idx.runs.get(rid)
            if cur is None or rec.rank() > cur.rank():
                idx.runs[rid] = rec
        for cid, p in cells.items():
            idx.cells.setdefault(cid, p)
    return idx
