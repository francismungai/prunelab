"""Run one or more job manifests back to back in a Colab runtime (single GPU), writing to Google Drive.

Called from the generated notebook (scripts/push_colab.py):
    python -m prunelab.colab --jobs J00,J02,J03 --runs-root /content/drive/MyDrive/prunelab_runs \
        --data-dir /content/data --budget-h 22 --expect-gpu L4

Each job writes to <runs-root>/<colab slug>/ (e.g. prunelab-colab-j02-struct). Every other job folder under
<runs-root> (earlier Colab jobs, Kaggle J01 copied there) is an input. Re-running the notebook resumes in place.
A smoke job (J00) acts as a gate: if any of its runs is not DONE, the chain stops.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import config as C
from .runner import load_manifest
from .version import PKG_ROOT


def colab_slug(manifest: dict) -> str:
    slug = manifest["slug"]
    return slug.replace("prunelab-", "prunelab-colab-", 1) if slug.startswith("prunelab-") else f"colab-{slug}"


def check_gpu(expect: str | None) -> str:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime -> Change runtime type -> L4 GPU")
    name = torch.cuda.get_device_name(0)
    if expect and expect.lower() not in name.lower():
        raise SystemExit(f"GPU is {name!r}, expected {expect}: Runtime -> Change runtime type -> {expect} GPU "
                         "(all real runs must use the same GPU type)")
    return name


def baseline_problems(summary: dict) -> list[str]:
    """Baselines that finished in this job with a final accuracy outside the expected range."""
    lo, hi = C.BASELINE_ACC_RANGE
    out = []
    for rid, r in (summary.get("runs") or {}).items():
        if rid.endswith("_base") and r.get("status") == "DONE":
            acc = r.get("acc_fp32")
            if not isinstance(acc, (int, float)) or not lo <= acc <= hi:
                out.append(f"{rid}={acc}")
    return out


def run_chain(jobs: list[str], runs_root: Path, data_dir: Path, budget_h: float, expect_gpu: str | None,
              local: bool = False, fake_data: bool = False) -> int:
    chain_start = time.time()
    gpu = "cpu (local test)" if local else check_gpu(expect_gpu)
    print(f"[colab] GPU {gpu}; jobs {jobs}; runs root {runs_root}; budget {budget_h} h", flush=True)
    runs_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PKG_ROOT.parent) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PRUNELAB_PLATFORM", "colab")
    for job in jobs:
        m = load_manifest(job)
        out = runs_root / colab_slug(m)
        args = [sys.executable, "-m", "prunelab.runner", "--job", job, "--out", str(out), "--inputs", str(runs_root),
                "--data-dir", str(data_dir), "--job-start", str(chain_start), "--budget-h", str(budget_h)]
        if local:
            args += ["--local", "--smoke", "--tiny-test"]
        if fake_data:
            args += ["--fake-data"]
        print(f"\n[colab] ===== {job} -> {out} =====", flush=True)
        rc = subprocess.run(args, env=env).returncode
        summ = json.loads((out / "job_summary.json").read_text()) if (out / "job_summary.json").exists() else {}
        counts = summ.get("counts", {})
        n = len(m["runs"])
        print(f"[colab] {job} finished rc={rc} counts={counts} wall_h={summ.get('wall_h')}", flush=True)
        if m.get("smoke") and counts.get("DONE", 0) != n:
            print(f"[colab] STOP: smoke job {job} has {counts.get('DONE', 0)}/{n} DONE", flush=True)
            return 1
        bad = baseline_problems(summ) if not m.get("smoke") and not local else []
        if bad:
            print(f"[colab] STOP: baseline accuracy outside {C.BASELINE_ACC_RANGE}: {bad}", flush=True)
            return 1
        if counts.get("PAUSED") or counts.get("PENDING") or counts.get("BLOCKED"):
            done = counts.get("DONE", 0) + counts.get("DONE_IN_INPUT", 0)
            if done == 0 and not counts.get("PAUSED"):
                print(f"[colab] STOP: {job} could not start any run (dependencies missing?): {counts}", flush=True)
                return 1
            print("[colab] STOP: time budget reached or runs left over; re-run the notebook to resume", flush=True)
            return 0
    print(f"[colab] all jobs finished in {(time.time() - chain_start) / 3600:.2f} h", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", required=True, help="comma-separated job ids, run in order")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--data-dir", default="/content/data")
    ap.add_argument("--budget-h", type=float, default=22.0)
    ap.add_argument("--expect-gpu", default="L4")
    ap.add_argument("--local-test", action="store_true", help="CPU + smoke settings, for testing this module")
    ap.add_argument("--fake-data", action="store_true")
    a = ap.parse_args(argv)
    return run_chain([j.strip() for j in a.jobs.split(",") if j.strip()], Path(a.runs_root), Path(a.data_dir),
                     a.budget_h, a.expect_gpu, a.local_test, a.fake_data)


if __name__ == "__main__":
    sys.exit(main())
