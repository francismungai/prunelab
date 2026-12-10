"""Wait (reading Drive locally, no API calls) until a Colab job folder reaches a state, then print a summary.

    python scripts/watch_colab.py --job J00 --until started     # job folder + marker exist
    python scripts/watch_colab.py --job J00 --until finished    # job_summary.json exists
Exits early (code 2) if nothing changes on Drive for --stall-min minutes after the job started.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from _common import load_manifest, now_local
from pull_colab import drive_runs, show_status

sys.path.insert(0, "src")
from prunelab.colab import colab_slug  # noqa: E402


def newest_mtime(p) -> float:
    # an empty, just-created job folder counts from its own mtime (not from 1970, which looked like a stall)
    return max((f.stat().st_mtime for f in p.rglob("*") if f.is_file()), default=p.stat().st_mtime)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True)
    ap.add_argument("--until", choices=["started", "finished"], default="finished")
    ap.add_argument("--every-s", type=int, default=120)
    ap.add_argument("--stall-min", type=float, default=45)
    a = ap.parse_args()
    d = drive_runs() / colab_slug(load_manifest(a.job))
    while True:
        if a.until == "started" and (d / "prunelab_job_marker.json").exists():
            print(f"{now_local()} {d.name}: started")
            show_status()
            return 0
        if a.until == "finished" and (d / "job_summary.json").exists():
            s = json.loads((d / "job_summary.json").read_text())
            print(f"{now_local()} {d.name}: finished counts={s.get('counts')} wall_h={s.get('wall_h')}")
            return 0
        if d.exists():
            age_min = (time.time() - newest_mtime(d)) / 60
            if age_min > a.stall_min:
                print(f"{now_local()} {d.name}: no file changes for {age_min:.0f} min (stalled or disconnected?)")
                show_status()
                return 2
        time.sleep(a.every_s)


if __name__ == "__main__":
    sys.exit(main())
