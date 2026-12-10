"""Deployment sweep (jobs C01-C03): INT8 PTQ, CPU accuracy, sizes and CPU latency for every
DONE run found in the inputs, all in one CPU session.

Phase 1 (all CPU threads): per model, load final.pt, FX static PTQ (32 calibration batches), test accuracy
FP32 + INT8 on the full test set, state_dict sizes raw + gzip. Results are written after every model.
Phase 2 (C.LAT_THREADS threads): latency of every FP32 and INT8 model, batch 1, 100 warm-up + 500 timed runs;
the whole sweep is repeated LAT_PASSES times, each pass in a freshly shuffled order (FP32 and INT8 entries
mixed). Raw rows are appended after every measurement.
Output: deploy.csv (one row per model and pass), deploy_acc.json, latency_raw.csv, job_summary.json.

Called by runner.main() when the manifest has "mode": "deploy".
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from . import config as C
from .checkpoint import append_jsonl, atomic_write_json, atomic_write_text, read_json
from .data import CIFAR10Device
from .deploy import eval_cpu, load_final_model
from .discovery import discover_inputs
from .guard import TimeGuard
from .latency import measure_latency
from .measure import size_bytes
from .quantize import pick_engine, quantize_ptq_fx
from .version import get_code_version

MODELS_INDEX = "models_index.json"
DEPLOY_COLS = ["run_id", "pass", "acc_fp32", "acc_fp32_cpu", "acc_int8", "int8_drop", "size_fp32", "size_fp32_gz",
               "size_int8", "size_int8_gz", "lat_fp32_med", "lat_fp32_p90", "lat_int8_med", "lat_int8_p90",
               "order_fp32", "order_int8", "threads", "engine", "torch", "cpu_model", "job"]
LAT_COLS = ["pass", "order", "run_id", "precision", "median_ms", "p90_ms", "threads", "warmup", "iters", "t"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_model() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=30).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def find_models_index(inputs: Optional[Path]) -> Optional[dict]:
    """Merge every models_index.json under `inputs` (one per models dataset; a run listed twice must agree)."""
    if not inputs or not Path(inputs).is_dir():
        return None
    merged: dict = {"runs": {}}
    found = False
    for dirpath, _, files in os.walk(inputs, followlinks=True):
        if MODELS_INDEX in files:
            found = True
            for rid, v in ((read_json(Path(dirpath) / MODELS_INDEX) or {}).get("runs") or {}).items():
                old = merged["runs"].get(rid)
                if old and old.get("sha256") != v.get("sha256"):
                    raise RuntimeError(f"{rid}: conflicting sha256 in two models indexes")
                merged["runs"][rid] = v
    return merged if found else None


def _append_csv(path: Path, cols: List[str], row: dict) -> None:
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def run_deploy(manifest: dict, out: Path, inputs: Optional[Path], data_dir: Optional[Path] = None,
               job_start: Optional[float] = None, budget_s: float = C.JOB_TIME_BUDGET_H * 3600,
               fake_data: bool = False, local: bool = False) -> int:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    guard = TimeGuard(job_start or time.time(), budget_s)
    job = manifest["job_id"]
    cfg = {"threads": C.LAT_THREADS, "warmup": C.LAT_WARMUP, "iters": C.LAT_ITERS, "passes": C.LAT_PASSES,
           "calib_batches": C.CALIB_BATCHES, "max_eval_images": None, "seed": 0}
    cfg.update(manifest.get("deploy") or {})
    log_path = out / "job_log.jsonl"

    def log(msg: str) -> None:
        print(f"[deploy {time.strftime('%H:%M:%S')} +{guard.elapsed() / 60:.1f}m] {msg}", flush=True)

    env = {"torch": torch.__version__, "cpu_model": cpu_model(), "cpu_count": os.cpu_count(),
           "quant_engines": list(torch.backends.quantized.supported_engines), "python": platform.python_version()}
    atomic_write_json(out / C.MARKER_NAME, {"job_id": job, "slug": manifest.get("slug"), "mode": "deploy",
                                            "code_version": get_code_version(), "start_time": time.time(),
                                            "smoke": False, "deploy_config": cfg, "env": env,
                                            "platform": os.environ.get("PRUNELAB_PLATFORM",
                                                                       "local" if local else "kaggle")})
    log(f"job {job} env {env} config {cfg}")

    # ---------------------------------------------------------------- inputs
    idx = discover_inputs(inputs, exclude=out)
    index = find_models_index(inputs) or {}
    wanted = list(manifest.get("runs") or []) or sorted(r for r in idx.runs if idx.done(r))
    found = [r for r in wanted if idx.done(r)]
    missing = [r for r in wanted if not idx.done(r)]
    bad_hash = []
    for rid in found:
        exp = (index.get("runs") or {}).get(rid, {}).get("sha256")
        if exp and sha256(idx.runs[rid].path / "final.pt") != exp:
            bad_hash.append(rid)
    found = [r for r in found if r not in bad_hash]
    log(f"{len(found)} models to measure; missing {missing}; sha256 mismatch {bad_hash}")
    append_jsonl(log_path, {"event": "inputs", "found": found, "missing": missing, "bad_hash": bad_hash,
                            "index_runs": len(index.get("runs") or {})})

    # ---------------------------------------------------------------- data
    if fake_data:
        data = CIFAR10Device.synthetic(512, 256, device="cpu")
    else:
        data = CIFAR10Device.from_torchvision(data_dir or C.default_data_dir(), device="cpu", download=True)
    engine = pick_engine()

    # ---------------------------------------------------------------- phase 1: PTQ, accuracy, sizes
    torch.set_num_threads(os.cpu_count() or 1)
    acc_path = out / "deploy_acc.json"
    acc: Dict[str, dict] = read_json(acc_path, {}) or {}
    models: Dict[str, Dict[str, torch.nn.Module]] = {}
    t_phase1 = time.time()
    for i, rid in enumerate(found):
        rd = idx.runs[rid].path
        fp32 = load_final_model(rd / "final.pt")
        q, eng = quantize_ptq_fx(fp32, data.calib_batches(cfg["calib_batches"]), engine)
        models[rid] = {"fp32": fp32, "int8": q}
        if rid not in acc:
            t0 = time.time()
            met = read_json(rd / "metrics.json", {}) or {}
            raw32, gz32 = size_bytes(fp32.state_dict())
            raw8, gz8 = size_bytes(q.state_dict())
            a32 = eval_cpu(fp32, data, cfg["max_eval_images"])
            a8 = eval_cpu(q, data, cfg["max_eval_images"])
            acc[rid] = {"acc_fp32": met.get("acc_fp32"), "acc_fp32_cpu": round(a32, 4), "acc_int8": round(a8, 4),
                        "int8_drop": round(a32 - a8, 4), "size_fp32": raw32, "size_fp32_gz": gz32,
                        "size_int8": raw8, "size_int8_gz": gz8, "engine": eng,
                        "source": str(rd), "seconds": round(time.time() - t0, 1)}
            atomic_write_json(acc_path, acc)
        r = acc[rid]
        log(f"[{i + 1}/{len(found)}] {rid}: fp32 {r['acc_fp32_cpu']:.2f} (gpu {r['acc_fp32']}) "
            f"int8 {r['acc_int8']:.2f} drop {r['int8_drop']:+.2f}; int8 {r['size_int8'] / 1e6:.1f} MB "
            f"({r['seconds']} s)")
    phase1_s = time.time() - t_phase1

    # ---------------------------------------------------------------- phase 2: latency
    lat_path = out / "latency_raw.csv"
    if lat_path.exists():
        lat_path.unlink()  # latency must come from one uninterrupted sweep in this session
    entries = [(rid, p) for rid in found for p in ("fp32", "int8")]
    rng = random.Random(cfg["seed"])
    lat: Dict[tuple, dict] = {}
    complete_passes = 0
    t_phase2 = time.time()
    per_meas = None
    for p in range(int(cfg["passes"])):
        order = entries[:]
        rng.shuffle(order)
        if per_meas is not None and guard.remaining() < per_meas * len(order) * 1.2 + C.SAFETY_MARGIN_MIN * 60:
            log(f"STOP before pass {p}: not enough time left ({guard.remaining() / 3600:.2f} h)")
            break
        for pos, (rid, prec) in enumerate(order):
            t0 = time.time()
            r = measure_latency(models[rid][prec], threads=cfg["threads"], warmup=cfg["warmup"], iters=cfg["iters"])
            row = {"pass": p, "order": pos, "run_id": rid, "precision": prec, "median_ms": round(r["median_ms"], 4),
                   "p90_ms": round(r["p90_ms"], 4), "threads": r["threads"], "warmup": r["warmup"],
                   "iters": r["iters"], "t": round(time.time(), 1)}
            _append_csv(lat_path, LAT_COLS, row)
            lat[(p, rid, prec)] = row
            dt = time.time() - t0
            per_meas = dt if per_meas is None else 0.9 * per_meas + 0.1 * dt
        complete_passes = p + 1
        log(f"latency pass {p} done ({len(order)} measurements)")
    phase2_s = time.time() - t_phase2

    # ---------------------------------------------------------------- deploy.csv
    rows = []
    for p in range(complete_passes):
        for rid in found:
            a = acc[rid]
            f, q8 = lat[(p, rid, "fp32")], lat[(p, rid, "int8")]
            rows.append({"run_id": rid, "pass": p, **{k: a[k] for k in ("acc_fp32", "acc_fp32_cpu", "acc_int8",
                                                                        "int8_drop", "size_fp32", "size_fp32_gz",
                                                                        "size_int8", "size_int8_gz", "engine")},
                         "lat_fp32_med": f["median_ms"], "lat_fp32_p90": f["p90_ms"],
                         "lat_int8_med": q8["median_ms"], "lat_int8_p90": q8["p90_ms"],
                         "order_fp32": f["order"], "order_int8": q8["order"], "threads": f["threads"],
                         "torch": env["torch"], "cpu_model": env["cpu_model"], "job": job})
    with open(out / "deploy.csv.tmp", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=DEPLOY_COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(out / "deploy.csv.tmp", out / "deploy.csv")

    big_drop = {rid: acc[rid]["int8_drop"] for rid in found if abs(acc[rid]["int8_drop"]) > 1.0}
    summary = {"job_id": job, "mode": "deploy", "code_version": get_code_version(), "env": env, "config": cfg,
               "n_models": len(found), "missing": missing, "bad_hash": bad_hash,
               "latency_passes_complete": complete_passes, "phase1_h": round(phase1_s / 3600, 3),
               "phase2_h": round(phase2_s / 3600, 3), "wall_h": round(guard.elapsed() / 3600, 3),
               "int8_drop_over_1pt": big_drop, "deploy_rows": len(rows),
               "complete": complete_passes == int(cfg["passes"]) and not missing and not bad_hash}
    atomic_write_json(out / "job_summary.json", summary)
    atomic_write_text(out / "DEPLOY_DONE" if summary["complete"] else out / "DEPLOY_INCOMPLETE",
                      json.dumps({k: summary[k] for k in ("n_models", "latency_passes_complete", "complete")}))
    log(f"summary: {json.dumps({k: v for k, v in summary.items() if k not in ('env', 'config')})}")
    return 0
