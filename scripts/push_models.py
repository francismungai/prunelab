"""Upload every DONE run's final model as the private Kaggle dataset <user>/prunelab-models (input of C01).

The models were trained on Colab, so they are not outputs of Kaggle kernels; C01 reads them from this dataset.
Layout inside the archive mirrors a job output so `discovery.discover_inputs` finds them unchanged:
    models_index.json                         run_id -> sha256 of final.pt, source job, GPU accuracy
    <job slug>/prunelab_job_marker.json
    <job slug>/runs/<run_id>/{final.pt, metrics.json, meta.json, status.json, DONE}

    python scripts/push_models.py            # dry run: list runs, sizes
    python scripts/push_models.py --yes      # build the archive and create/version the dataset
    python scripts/push_models.py --slug prunelab-models-extra --only-new --yes
        # only runs not already in prunelab-models (per kaggle/models_dataset_state.json), as a second dataset;
        # a deploy job lists both datasets and merges their models_index.json files.
The archive is staged outside the repo (~/.cache/prunelab/models_upload) so Google Drive does not sync it, and
deleted after a successful upload (it can be rebuilt; the local disk is small).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
from pathlib import Path

from _common import ARTIFACTS, PUSH_LOG, ROOT, USER, append_jsonl, kaggle, now_local

from prunelab import config as C
from prunelab.checkpoint import read_json

DATASET_SLUG = "prunelab-models"
DATASET = f"{USER}/{DATASET_SLUG}"
STAGE = Path.home() / ".cache" / "prunelab" / "models_upload"
STATE = ROOT / "kaggle" / "models_dataset_state.json"
RUN_FILES = ("final.pt", "metrics.json", "meta.json", "status.json", "DONE")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect() -> dict:
    """run_id -> {path, slug, marker} for every DONE run in non-smoke job outputs under artifacts/."""
    runs: dict = {}
    for marker in sorted(ARTIFACTS.rglob(C.MARKER_NAME)):
        m = read_json(marker, {}) or {}
        if m.get("smoke") or m.get("mode") == "deploy":
            continue
        root = marker.parent
        slug = root.relative_to(ARTIFACTS).parts[0]
        for d in sorted((root / "runs").iterdir()) if (root / "runs").is_dir() else []:
            if (d / "DONE").is_file() and (d / "final.pt").is_file():
                if d.name in runs:
                    raise SystemExit(f"{d.name} is DONE in two jobs ({runs[d.name]['slug']}, {slug}): resolve first")
                runs[d.name] = {"path": d, "slug": slug, "marker": marker}
    return runs


def state_path(slug: str) -> Path:
    return STATE if slug == DATASET_SLUG else ROOT / "kaggle" / f"models_dataset_state_{slug}.json"


def wait_ready(dataset: str = DATASET, timeout_s: int = 3600, every_s: int = 30) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = kaggle("datasets", "status", dataset, check=False, quiet=True)
        s = (r.stdout or r.stderr or "").strip().splitlines()
        s = s[-1].strip().lower() if s else ""
        print(f"  dataset status: {s or '?'} ({time.time() - t0:.0f}s)", flush=True)
        if s == "ready":
            return
        if "error" in s or "fail" in s:
            raise SystemExit(f"dataset processing failed: {s}")
        time.sleep(every_s)
    raise SystemExit("dataset not ready in time")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--slug", default=DATASET_SLUG, help="Kaggle dataset slug (default prunelab-models)")
    ap.add_argument("--only-new", action="store_true",
                    help="skip runs already uploaded to any earlier models dataset (kaggle/models_dataset_state*.json)")
    a = ap.parse_args()
    dataset_slug, dataset = a.slug, f"{USER}/{a.slug}"
    runs = collect()
    if a.only_new:
        if dataset_slug == DATASET_SLUG:
            raise SystemExit("--only-new needs a different --slug (it would replace the existing dataset)")
        # every earlier dataset (prunelab-models + each *-extra*), except the one being (re)built
        states = [STATE] + sorted(p for p in (ROOT / "kaggle").glob("models_dataset_state_*.json")
                                  if p != state_path(dataset_slug))
        have = set()
        for p in states:
            have |= set((read_json(p, {}) or {}).get("runs") or [])
        if not have:
            raise SystemExit(f"{STATE} lists no uploaded runs")
        print(f"--only-new: skipping {len(have)} runs already in {', '.join(p.name for p in states)}")
        runs = {k: v for k, v in runs.items() if k not in have}
    total = sum((r["path"] / "final.pt").stat().st_size for r in runs.values())
    print(f"{dataset}: {len(runs)} DONE runs, final.pt total {total / 1e9:.2f} GB (uncompressed)")
    for rid in sorted(runs):
        print(f"  {rid:32s} {runs[rid]['slug']}")
    if not a.yes:
        print("dry run: nothing built or uploaded (re-run with --yes)")
        return
    STAGE.mkdir(parents=True, exist_ok=True)
    for f in STAGE.iterdir():
        f.unlink()
    if not runs:
        raise SystemExit("nothing to upload")
    index = {"created": now_local(), "dataset": dataset, "runs": {}}
    for rid, r in sorted(runs.items()):
        met = read_json(r["path"] / "metrics.json", {}) or {}
        index["runs"][rid] = {"sha256": sha256(r["path"] / "final.pt"), "job_slug": r["slug"],
                              "acc_fp32": met.get("acc_fp32")}
    (STAGE / "models_index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    arc = STAGE / "prunelab_models.tar.gz"
    t0 = time.time()
    with tarfile.open(arc, "w:gz", compresslevel=6) as t:
        t.add(STAGE / "models_index.json", arcname="models_index.json")
        for slug in sorted({r["slug"] for r in runs.values()}):
            mk = next(r["marker"] for r in runs.values() if r["slug"] == slug)
            t.add(mk, arcname=f"{slug}/{C.MARKER_NAME}")
        for rid, r in sorted(runs.items()):
            for fn in RUN_FILES:
                p = r["path"] / fn
                if p.is_file():
                    t.add(p, arcname=f"{r['slug']}/runs/{rid}/{fn}")
    print(f"archive {arc} {arc.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    (STAGE / "dataset-metadata.json").write_text(json.dumps(
        {"title": dataset_slug, "id": dataset, "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    exists = kaggle("datasets", "status", dataset, check=False, quiet=True).returncode == 0
    msg = f"{len(runs)} models {now_local()}"
    if exists:
        kaggle("datasets", "version", "-p", str(STAGE), "-m", msg, "-r", "skip", "-q")
    else:
        kaggle("datasets", "create", "-p", str(STAGE), "-r", "skip", "-q")
    time.sleep(10)
    wait_ready(dataset)
    state_path(dataset_slug).write_text(json.dumps({"dataset": dataset, "n_runs": len(runs), "runs": sorted(runs),
                                                    "uploaded": now_local()}, indent=2) + "\n", encoding="utf-8")
    append_jsonl(PUSH_LOG, {"when": now_local(), "what": "models", "dataset": dataset, "n_runs": len(runs),
                            "action": "version" if exists else "create"})
    arc.unlink()   # uploaded and ready; free the local disk (rebuildable)
    print(f"{dataset} ready with {len(runs)} models (local archive deleted)")


if __name__ == "__main__":
    main()
