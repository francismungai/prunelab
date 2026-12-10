"""Download a finished job's outputs into artifacts/<slug>/ and verify them.

Checks: marker present, job_summary.json parses, every DONE run has final.pt + metrics.json + history.csv.
Copies timing.json / job_summary.json / job_env.json into results/raw/. Never deletes anything.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from _common import ARTIFACTS, PUSH_LOG, RESULTS_RAW, append_jsonl, kaggle, kernel_ref, now_local, quota
from job_status import latest_slug

from prunelab import config as C


def find_job_root(dest: Path) -> Path | None:
    for p in dest.rglob(C.MARKER_NAME):
        return p.parent
    return None


def verify(root: Path) -> dict:
    rep = {"marker": (root / C.MARKER_NAME).is_file(), "summary_ok": False, "done": [], "bad_done": [],
           "paused": [], "failed": [], "other": []}
    try:
        summ = json.loads((root / "job_summary.json").read_text(encoding="utf-8"))
        rep["summary_ok"] = True
        rep["wall_h"] = summ.get("wall_h")
        rep["counts"] = summ.get("counts")
    except (FileNotFoundError, json.JSONDecodeError) as e:
        rep["summary_error"] = repr(e)
    runs = root / "runs"
    for d in sorted(runs.iterdir()) if runs.is_dir() else []:
        st = {}
        try:
            st = json.loads((d / "status.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if (d / "DONE").is_file():
            missing = [f for f in ("final.pt", "metrics.json", "history.csv") if not (d / f).is_file()]
            (rep["bad_done"] if missing else rep["done"]).append(d.name if not missing else f"{d.name} missing {missing}")
        elif st.get("status") == "PAUSED":
            rep["paused"].append(f"{d.name} ({st.get('epochs_done')}/{st.get('epochs_total')})")
        elif st.get("status") == "FAILED":
            rep["failed"].append(f"{d.name}: {st.get('error', '')[:150]}")
        else:
            rep["other"].append(f"{d.name}: {st.get('status')}")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True)
    ap.add_argument("--slug", default=None)
    ap.add_argument("--force", action="store_true", help="download again into an existing folder")
    a = ap.parse_args()
    slug = a.slug or latest_slug(a.job)
    dest = ARTIFACTS / slug
    if dest.exists() and any(dest.iterdir()) and not a.force:
        print(f"{dest} already has files; verifying only (use --force to re-download)")
    else:
        dest.mkdir(parents=True, exist_ok=True)
        print(f"downloading {kernel_ref(slug)} -> {dest}")
        kaggle("kernels", "output", kernel_ref(slug), "-p", str(dest), "-o", "-q")
    if not (dest / "kernel.log").exists():
        r = kaggle("kernels", "logs", kernel_ref(slug), check=False, quiet=True)
        (dest / "kernel.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    root = find_job_root(dest)
    if root is None:
        err = dest / "ENTRY_ERROR.txt"
        print("NO MARKER FOUND: the runner never started." + (f"\n{err.read_text()[:3000]}" if err.exists() else ""))
        return 2
    rep = verify(root)
    print(json.dumps(rep, indent=2))
    RESULTS_RAW.mkdir(parents=True, exist_ok=True)
    (RESULTS_RAW / "job_summaries").mkdir(exist_ok=True)
    for name in ("job_summary.json", "job_env.json", "deploy_check.json"):
        if (root / name).is_file():
            shutil.copy2(root / name, RESULTS_RAW / "job_summaries" / f"{slug}__{name}")
    if (root / "timing.json").is_file():
        t = json.loads((root / "timing.json").read_text(encoding="utf-8"))
        if t.get("device", "cpu") != "cpu":
            shutil.copy2(root / "timing.json", RESULTS_RAW / f"timing_{slug}.json")
            shutil.copy2(root / "timing.json", RESULTS_RAW / "timing.json")
            print(f"timing.json updated from {slug}: {t.get('sec_per_epoch')}")
    q = quota()
    append_jsonl(PUSH_LOG, {"when": now_local(), "what": "pull", "job": a.job, "slug": slug,
                            "wall_h": rep.get("wall_h"), "counts": rep.get("counts"),
                            "quota_used_after_h": q["used_h"] if q else None})
    if q:
        print(f"Kaggle GPU quota now: used {q['used_h']:.2f} h, remaining {q['remaining_h']:.2f} h")
    ok = rep["marker"] and rep["summary_ok"] and not rep["bad_done"]
    print("VERIFY OK" if ok else "VERIFY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
