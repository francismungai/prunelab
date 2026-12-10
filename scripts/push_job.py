"""Build kaggle/build/<slug>/ (entry.py + kernel-metadata.json) and push it as a background run.

Without --yes this only prints the estimate and builds the folder (a dry run); check the estimate, then
re-run with --yes. A slug that already exists on Kaggle is never re-pushed: use --slug <slug>-r2.
"""
from __future__ import annotations

import argparse
import heapq
import json
import shutil

from _common import (BUILD, CODE_DATASET, PUSH_LOG, ROOT, USER, append_jsonl, kaggle, kernel_ref, load_manifest,
                     now_local, quota, read_jsonl)
from prunelab import config as C
from prunelab.registry import get_run, load_timing

ACCELERATOR = "NvidiaTeslaT4"   # "GPU T4 x2" per Kaggle CLI 2.2.5 help


def kernel_exists(slug: str) -> bool:
    return kaggle("kernels", "status", kernel_ref(slug), check=False, quiet=True).returncode == 0


def running_kernels() -> list[str]:
    """Our previously pushed job kernels that are still queued/running."""
    out = []
    for e in read_jsonl(PUSH_LOG):
        if e.get("what") != "job":
            continue
        r = kaggle("kernels", "status", kernel_ref(e["slug"]), check=False, quiet=True)
        s = r.stdout.lower()
        if "running" in s or "queued" in s:
            out.append(e["slug"])
    return sorted(set(out))


def estimate(manifest: dict, n_gpus: int = 2) -> dict:
    if manifest.get("mode") == "deploy":  # CPU job: no GPU quota; estimate comes from the manifest
        h = float(manifest.get("est_wall_h", 0))
        return {"n_runs": len(manifest.get("runs", [])), "gpu_seconds_sum": 0.0, "wall_h": h, "wall_h_uncapped": h,
                "fits_one_session": h <= C.JOB_TIME_BUDGET_H, "timing_source": "manifest est_wall_h (CPU job)"}
    timing = load_timing(ROOT / "results" / "raw" / "timing.json")
    runs = [get_run(r, timing) for r in manifest["runs"]]
    if manifest.get("smoke"):
        sm = manifest["smoke"]
        frac = (sm.get("n_train") or C.N_TRAIN_FULL) / C.N_TRAIN_FULL
        per_run = [sm["epochs"] * 15.0 * frac * 3 + 90 for _ in runs]  # tiny epochs + model build/measure/prune
        extras = 600 if "timing" in manifest.get("extras", []) else 0
        extras += 300 if "deploy_check" in manifest.get("extras", []) else 0
    else:
        per_run = [r.est_seconds for r in runs]
        extras = 300 if "timing" in manifest.get("extras", []) else 0
    # LPT packing onto n GPUs (baselines first is ignored here; fine for an estimate)
    loads = [0.0] * max(n_gpus, 1)
    heapq.heapify(loads)
    for s in sorted(per_run, reverse=True):
        heapq.heappush(loads, heapq.heappop(loads) + s)
    wall_s = max(loads) + extras + 300  # + setup (pip, data download, cudnn autotune)
    budget_s = C.JOB_TIME_BUDGET_H * 3600
    return {"n_runs": len(runs), "gpu_seconds_sum": sum(per_run), "wall_h": min(wall_s, budget_s) / 3600,
            "wall_h_uncapped": wall_s / 3600, "fits_one_session": wall_s <= budget_s,
            "timing_source": (timing or {}).get("job_id") or "defaults (no timing.json yet)"}


def build_folder(job: str, manifest: dict, slug: str, code_version: str) -> dict:
    d = BUILD / slug
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():  # overwrite in place: Google Drive sync can lock the folder against rmtree
        if f.is_file() and f.name not in ("entry.py", "kernel-metadata.json"):
            f.unlink()
    tpl = (ROOT / "kaggle" / "entry.py").read_text(encoding="utf-8")
    entry = tpl.replace('"__JOB_ID__"', json.dumps(job)).replace('"__EXPECTED_CODE_VERSION__"', json.dumps(code_version))
    (d / "entry.py").write_text(entry, encoding="utf-8", newline="\n")
    gpu = manifest.get("machine", "gpu") == "gpu"
    meta = {"id": kernel_ref(slug), "title": slug, "code_file": "entry.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [CODE_DATASET] + [f"{USER}/{d}" for d in manifest.get("datasets", [])],
            "kernel_sources": [kernel_ref(s) for s in manifest.get("inputs", [])],
            "competition_sources": [], "model_sources": []}
    if gpu:
        meta["machine_shape"] = ACCELERATOR
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True)
    ap.add_argument("--slug", default=None, help="override slug (retries: <slug>-r2, -r3, ...)")
    ap.add_argument("--timeout-s", type=int, default=None, help="kernel run-time cap (default: manifest)")
    ap.add_argument("--yes", action="store_true", help="actually push (after checking the estimate)")
    a = ap.parse_args()

    m = load_manifest(a.job)
    slug = a.slug or m["slug"]
    state = json.loads((ROOT / "kaggle" / "code_dataset_state.json").read_text())
    code_version = state["version"]
    from _common import bundle_matches
    if not bundle_matches(state["commit"]):
        raise SystemExit(f"src/, jobs/ or requirements-kaggle.txt changed since the code dataset ({code_version}): "
                         "commit, then run scripts/push_code.py")

    est = estimate(m)
    q = quota()
    timeout = a.timeout_s or m.get("timeout_s")
    print(f"=== {a.job} -> {kernel_ref(slug)} ({m.get('machine', 'gpu').upper()}, {ACCELERATOR if m.get('machine', 'gpu') == 'gpu' else 'no accelerator'})")
    print(f"runs: {est['n_runs']}  smoke: {bool(m.get('smoke'))}  inputs: {m.get('inputs')}  extras: {m.get('extras')}")
    print(f"estimated wall time: {est['wall_h']:.2f} h (uncapped {est['wall_h_uncapped']:.2f} h, "
          f"fits one 11 h session: {est['fits_one_session']}); summed run time {est['gpu_seconds_sum'] / 3600:.2f} GPU-h")
    print(f"timing source: {est['timing_source']}; run-time cap: {timeout or 'none (12 h Kaggle max)'} s")
    if q:
        print(f"Kaggle GPU quota: used {q['used_h']:.2f} h, remaining {q['remaining_h']:.2f} h of {q['total_h']:.0f} h "
              f"(refresh {q['refresh']})")
    meta = build_folder(a.job, m, slug, code_version)
    print(f"built {(BUILD / slug).relative_to(ROOT)}; code {code_version}")

    if kernel_exists(slug):
        raise SystemExit(f"kernel {kernel_ref(slug)} already exists: never re-push a slug; use --slug {slug}-r2")
    busy = running_kernels()
    if busy and m.get("machine", "gpu") == "gpu":
        raise SystemExit(f"GPU kernels still running: {busy}; never run two GPU kernels at once")
    if not a.yes:
        print("dry run: not pushed (re-run with --yes to push)")
        return
    args = ["kernels", "push", "-p", str(BUILD / slug)]
    if meta["enable_gpu"]:
        args += ["--accelerator", ACCELERATOR]
    if timeout:
        args += ["-t", str(int(timeout))]
    kaggle(*args)
    append_jsonl(PUSH_LOG, {"when": now_local(), "what": "job", "job": a.job, "slug": slug, "ref": kernel_ref(slug),
                            "code_version": code_version, "est_wall_h": round(est["wall_h"], 2),
                            "quota_used_before_h": q["used_h"] if q else None, "timeout_s": timeout,
                            "user": USER})
    print(f"pushed {kernel_ref(slug)} at {now_local()}")


if __name__ == "__main__":
    main()
