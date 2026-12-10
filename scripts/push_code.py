"""Upload the code bundle as the private dataset <user>/prunelab-code and wait until it is ready.

First time: `kaggle datasets create`; afterwards `kaggle datasets version -m <git hash>`.
Skips the upload if the dataset already holds this exact version (unless --force).
"""
from __future__ import annotations

import argparse
import json
import time

from _common import BUILD, CODE_BUILD, CODE_DATASET, PUSH_LOG, append_jsonl, bundle_matches, kaggle, now_local, version_string
from build_code_bundle import build

STATE = BUILD.parent / "code_dataset_state.json"   # kaggle/code_dataset_state.json (committed)


def dataset_exists() -> bool:
    return kaggle("datasets", "status", CODE_DATASET, check=False, quiet=True).returncode == 0


def wait_ready(timeout_s: int = 900, every_s: int = 15) -> str:
    t0 = time.time()
    status = ""
    while time.time() - t0 < timeout_s:
        r = kaggle("datasets", "status", CODE_DATASET, check=False, quiet=True)
        status = (r.stdout or r.stderr).strip().splitlines()[-1].strip().lower() if (r.stdout or r.stderr) else ""
        print(f"  dataset status: {status or '?'} ({time.time() - t0:.0f}s)")
        if status == "ready":
            return status
        if "error" in status or "fail" in status:
            raise SystemExit(f"dataset processing failed: {status}")
        time.sleep(every_s)
    raise SystemExit(f"dataset not ready after {timeout_s}s (last status {status!r})")


def main(force: bool = False, allow_dirty: bool = False) -> str:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if state.get("commit") and bundle_matches(state["commit"]) and not force and dataset_exists():
        ver = state["version"]
        print(f"{CODE_DATASET} already holds the current code ({ver}); nothing to upload")
        wait_ready()
        return ver
    v = build(allow_dirty)
    ver = version_string(v)
    if dataset_exists():
        print(f"uploading new version of {CODE_DATASET}: {ver}")
        kaggle("datasets", "version", "-p", str(CODE_BUILD), "-m", ver, "-r", "skip", "-q")
        action = "version"
    else:
        print(f"creating private dataset {CODE_DATASET}: {ver}")
        kaggle("datasets", "create", "-p", str(CODE_BUILD), "-r", "skip", "-q")
        action = "create"
    time.sleep(10)
    wait_ready()
    STATE.write_text(json.dumps({"dataset": CODE_DATASET, "version": ver, "commit": v["commit"], "commit_full": v["commit_full"],
                                 "uploaded": now_local()}, indent=2) + "\n", encoding="utf-8")
    append_jsonl(PUSH_LOG, {"when": now_local(), "what": "code", "action": action,
                                                     "dataset": CODE_DATASET, "version": ver})
    print(f"{CODE_DATASET} ready at {ver}")
    return ver


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    main(a.force, a.allow_dirty)
