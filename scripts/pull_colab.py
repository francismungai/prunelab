"""Copy a Colab job's outputs from Google Drive (My Drive/prunelab_runs/<slug>/) into artifacts/<slug>/ and verify.

    python scripts/pull_colab.py --job J02            # copies new/changed files, never deletes anything
    python scripts/pull_colab.py --status             # progress of every Colab job folder on Drive (read-only)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from _common import ARTIFACTS, PUSH_LOG, RESULTS_RAW, append_jsonl, load_manifest, now_local
from pull_job import verify
from push_colab import RUNS_SUBDIR, local_my_drive

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prunelab.colab import colab_slug  # noqa: E402


def drive_runs() -> Path:
    return local_my_drive() / RUNS_SUBDIR


def show_status() -> None:
    root = drive_runs()
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        counts: dict = {}
        running = []
        for rd in sorted((d / "runs").iterdir()) if (d / "runs").is_dir() else []:
            try:
                st = json.loads((rd / "status.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            counts[st["status"]] = counts.get(st["status"], 0) + 1
            if st["status"] == "RUNNING":
                running.append(f"{rd.name} {st.get('epochs_done')}/{st.get('epochs_total')}")
        done = (d / "job_summary.json").exists()
        print(f"{d.name}: {counts} {'(finished)' if done else ''} {('running: ' + ', '.join(running)) if running else ''}")


def copy_tree(src: Path, dst: Path) -> int:
    n = 0
    for f in src.rglob("*"):
        if f.is_dir() or f.name.endswith(".tmp"):
            continue
        t = dst / f.relative_to(src)
        if t.exists() and t.stat().st_size == f.stat().st_size and t.stat().st_mtime >= f.stat().st_mtime:
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", default=None)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status or not a.job:
        show_status()
        return 0
    slug = colab_slug(load_manifest(a.job))
    src = drive_runs() / slug
    if not src.is_dir():
        raise SystemExit(f"{src} not found (job not started, or Drive not synced yet)")
    dst = ARTIFACTS / slug
    n = copy_tree(src, dst)
    print(f"copied {n} new/changed files {src} -> {dst}")
    rep = verify(dst)
    print(json.dumps(rep, indent=2))
    (RESULTS_RAW / "job_summaries").mkdir(parents=True, exist_ok=True)
    for name in ("job_summary.json", "deploy_check.json"):
        if (dst / name).is_file():
            shutil.copy2(dst / name, RESULTS_RAW / "job_summaries" / f"{slug}__{name}")
    if (dst / "timing.json").is_file():
        t = json.loads((dst / "timing.json").read_text(encoding="utf-8"))
        if t.get("device", "cpu") != "cpu":
            shutil.copy2(dst / "timing.json", RESULTS_RAW / f"timing_{slug}.json")
            shutil.copy2(dst / "timing.json", RESULTS_RAW / "timing.json")
            print(f"timing.json updated from {slug}: {t.get('sec_per_epoch')}")
    append_jsonl(PUSH_LOG, {"when": now_local(), "what": "pull_colab", "job": a.job, "slug": slug,
                            "wall_h": rep.get("wall_h"), "counts": rep.get("counts")})
    ok = rep["marker"] and rep["summary_ok"] and not rep["bad_done"]
    print("VERIFY OK" if ok else "VERIFY INCOMPLETE (job still running, or problems above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
