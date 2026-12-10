"""Poll a job's kernel status gently. Never polls more often than every 5 minutes.

    python scripts/job_status.py --job J00            # one check
    python scripts/job_status.py --job J00 --wait     # poll every 5 min until finished
    python scripts/job_status.py --job J00 --wait --until-started   # ... until it leaves the queue
"""
from __future__ import annotations

import argparse
import sys
import time

from _common import PUSH_LOG, kaggle, kernel_ref, load_manifest, now_local, read_jsonl

FINAL = ("complete", "error", "cancel")
MIN_INTERVAL_S = 300


def latest_slug(job: str) -> str:
    pushes = [e for e in read_jsonl(PUSH_LOG) if e.get("what") == "job" and e.get("job") == job]
    return pushes[-1]["slug"] if pushes else load_manifest(job)["slug"]


def status(slug: str) -> str:
    r = kaggle("kernels", "status", kernel_ref(slug), check=False, quiet=True)
    text = (r.stdout + r.stderr).strip()
    low = text.lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in low:
            return s
    return text or "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True)
    ap.add_argument("--slug", default=None)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--until-started", action="store_true", help="with --wait: stop once it is no longer queued")
    ap.add_argument("--interval", type=int, default=MIN_INTERVAL_S)
    a = ap.parse_args()
    slug = a.slug or latest_slug(a.job)
    interval = max(a.interval, MIN_INTERVAL_S)
    while True:
        s = status(slug)
        print(f"{now_local()}  {kernel_ref(slug)}: {s}", flush=True)
        if a.until_started and "queued" not in s:
            return 0
        if not a.wait or any(f in s for f in FINAL):
            return 0 if "complete" in s or not a.wait else 1
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
