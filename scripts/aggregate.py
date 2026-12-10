"""artifacts/ -> results/raw/: runs.csv, histories.csv, jobs.csv, deploy.csv (+ deploy_latency_raw.csv),
masks_95.csv, paired_differences.csv.

    python scripts/aggregate.py
Only non-smoke job outputs count. A run DONE in two jobs is an error (it would be double counted).
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prunelab import config as C  # noqa: E402
from prunelab.registry import parse_run_id, registry_by_id  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
RAW = ROOT / "results" / "raw"

RUN_COLS = ["run_id", "seed", "type", "ratio", "condition", "tier", "epochs", "epochs_uncapped", "acc_fp32",
            "params", "nnz_params", "weight_sparsity", "macs_dense", "macs_effective", "size_fp32", "size_fp32_gz",
            "wall_time_s", "s_per_epoch", "job", "slug", "code_version", "platform", "gpu", "torch", "finished"]


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def job_roots() -> list[tuple[Path, dict]]:
    out = []
    for marker in sorted(ARTIFACTS.rglob(C.MARKER_NAME)) if ARTIFACTS.is_dir() else []:
        m = read_json(marker, {}) or {}
        out.append((marker.parent, m))
    return out


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def iso(t) -> str:
    if isinstance(t, (int, float)):
        return datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")
    return t or ""


def informative_channels(masks: dict) -> tuple[list[int], list[int], int]:
    """Channels of each conv layer still connected to the input through kept weights (mask = True), the number
    of kept weights per conv layer, and how many informative channels feed the classifier (layer-collapse check)."""
    import torch
    convs = sorted((k for k, v in masks.items() if v.dim() == 4), key=lambda k: int(k.split(".")[-1]))
    live = torch.ones(masks[convs[0]].shape[1], dtype=torch.bool)
    inf, nnz = [], []
    for k in convs:
        mk = masks[k]
        live = mk[:, live].flatten(1).any(1)
        inf.append(int(live.sum()))
        nnz.append(int(mk.sum()))
    return inf, nnz, inf[-1]


def masks_95(runs: list) -> None:
    """results/raw/masks_95.csv: one row per 95% unstructured cell (global `un`, layer-wise `ul`), from mask.pt."""
    from prunelab.prune import load_masks
    rows, done = [], set()
    for r in runs:
        if r["type"] not in ("un", "ul") or int(r["ratio"] or 0) != 95:
            continue
        cell = f"s{r['seed']}_{r['type']}95"
        mp = ARTIFACTS / r["slug"] / "runs" / r["run_id"] / "mask.pt"
        if cell in done or not mp.is_file():
            continue
        inf, nnz, cls = informative_channels(load_masks(mp))
        done.add(cell)
        rows.append({"cell": cell, "seed": r["seed"], "type": r["type"], "informative_into_classifier": cls,
                     "min_informative": min(inf), "informative_per_conv": " ".join(map(str, inf)),
                     "kept_weights_per_conv": " ".join(map(str, nnz))})
    write_csv(RAW / "masks_95.csv", ["cell", "seed", "type", "informative_into_classifier", "min_informative",
                                     "informative_per_conv", "kept_weights_per_conv"],
              sorted(rows, key=lambda x: (x["type"], x["seed"])))


def deploy_crosscheck(main_root: Path, others: list[Path]):
    """Per-model comparison of the chosen deploy sweep with every other complete sweep (models in both).

    Latencies are averaged over the passes of each sweep. Used to report how far absolute CPU numbers
    depend on the Kaggle CPU that a session happens to get."""
    import pandas as pd
    if not others:
        return None
    cols = ["acc_int8", "size_int8", "size_int8_gz", "lat_fp32_med", "lat_int8_med"]

    def load(root):
        d = pd.read_csv(root / "deploy.csv")
        g = d.groupby("run_id").agg({**{c: "mean" for c in cols}, "cpu_model": "first", "job": "first"})
        return g
    a = load(main_root)
    out = []
    for o in sorted(others):
        b = load(o)
        m = a.merge(b, left_index=True, right_index=True, how="inner", suffixes=("_main", "_other"))
        m = m.rename(columns={"cpu_model_main": "cpu_main", "cpu_model_other": "cpu_other",
                              "job_main": "job_main", "job_other": "job_other"})
        out.append(m.reset_index())
    return pd.concat(out, ignore_index=True)


def main() -> None:
    reg = registry_by_id()
    runs, hists, jobs, seen = [], [], [], {}
    deploy_src, deploy_key = None, None
    deploy_all = []   # every complete sweep with a deploy.csv, for the cross-sweep check
    for root, m in job_roots():
        slug = root.relative_to(ARTIFACTS).parts[0]
        if m.get("mode") == "deploy":   # CPU deploy sweep: no training runs; listed in jobs.csv for T5
            summ = read_json(root / "job_summary.json", {}) or {}
            # several sweeps (C01, C02): deploy.csv comes from the complete one with the most models, then latest id
            key = (bool(summ.get("complete")), summ.get("n_models") or 0, m.get("job_id") or "")
            if (root / "deploy.csv").is_file() and (deploy_src is None or key > deploy_key):
                deploy_src, deploy_key = root, key
            if (root / "deploy.csv").is_file() and summ.get("complete"):
                deploy_all.append(root)
            env = summ.get("env", {}) or {}
            jobs.append({"slug": slug, "job_id": m.get("job_id"), "platform": "kaggle-cpu", "smoke": False,
                         "code_version": m.get("code_version"),
                         "counts": json.dumps({"models": summ.get("n_models"), "complete": summ.get("complete")}),
                         "summary_wall_h": summ.get("wall_h"), "runs_done": 0, "gpu_h_runs": 0.0,
                         "first_start": "", "last_finish": "", "span_h": None,
                         "gpu": f"CPU ({env['cpu_model']})" if env.get("cpu_model") else "CPU"})
            continue
        summ = read_json(root / "job_summary.json", {}) or {}
        job = {"slug": slug, "job_id": m.get("job_id"), "platform": m.get("platform") or ("colab" if "colab" in slug else "kaggle"), "smoke": bool(m.get("smoke")),
               "code_version": m.get("code_version"), "counts": json.dumps(summ.get("counts", {})),
               "summary_wall_h": summ.get("wall_h"), "runs_done": 0, "gpu_h_runs": 0.0, "first_start": "",
               "last_finish": "", "span_h": None, "gpu": ""}
        starts, ends = [], []
        tj = read_json(root / "timing.json", {}) or {}
        if tj.get("device"):
            job["gpu"] = tj["device"]
        if not m.get("smoke"):
            for d in sorted((root / "runs").iterdir()) if (root / "runs").is_dir() else []:
                if not ((d / "DONE").is_file() and (d / "metrics.json").is_file()):
                    continue
                rid = d.name
                if rid in seen:
                    raise SystemExit(f"{rid} DONE in both {seen[rid]} and {slug}")
                seen[rid] = slug
                met = read_json(d / "metrics.json", {}) or {}
                meta = read_json(d / "meta.json", {}) or {}
                env = meta.get("env", {}) or {}
                p = parse_run_id(rid)
                spec = reg.get(rid)
                ep = met.get("epochs") or meta.get("epochs")
                row = {"run_id": rid, "seed": p["seed"], "type": p["kind"], "ratio": p.get("ratio") or 0,
                       "condition": p["condition"], "tier": spec.tier if spec else "", "epochs": ep,
                       "epochs_uncapped": meta.get("epochs_uncapped") or "",
                       **{k: met.get(k) for k in ("acc_fp32", "params", "nnz_params", "weight_sparsity", "macs_dense",
                                                  "macs_effective", "size_fp32", "size_fp32_gz", "wall_time_s",
                                                  "finished")},
                       "s_per_epoch": round(met["wall_time_s"] / ep, 3) if met.get("wall_time_s") and ep else "",
                       "job": m.get("job_id"), "slug": slug, "code_version": meta.get("code_version"),
                       "platform": env.get("platform", m.get("platform", "")), "gpu": env.get("gpu", ""),
                       "torch": env.get("torch", "")}
                runs.append(row)
                job["runs_done"] += 1
                job["gpu_h_runs"] += (met.get("wall_time_s") or 0) / 3600
                job["gpu"] = job["gpu"] or env.get("gpu", "")
                if meta.get("start_time"):
                    starts.append(meta["start_time"])
                if met.get("finished"):
                    ends.append(met["finished"])
                hp = d / "history.csv"
                if hp.is_file():
                    with open(hp, newline="", encoding="utf-8") as f:
                        for h in csv.DictReader(f):
                            hists.append({"run_id": rid, **h})
        if starts and ends:
            s0 = min(datetime.fromisoformat(iso(s)) for s in starts)
            e1 = max(datetime.fromisoformat(e) for e in ends)
            job.update(first_start=s0.isoformat(timespec="seconds"), last_finish=e1.isoformat(timespec="seconds"),
                       span_h=round((e1 - s0).total_seconds() / 3600, 3))
        job["gpu_h_runs"] = round(job["gpu_h_runs"], 3)
        jobs.append(job)

    order = {rid: i for i, rid in enumerate(reg)}
    runs.sort(key=lambda r: order.get(r["run_id"], 10**6))
    write_csv(RAW / "runs.csv", RUN_COLS, runs)
    hcols = ["run_id"] + sorted({k for h in hists for k in h if k != "run_id"},
                                key=lambda k: ["epoch", "lr", "train_loss", "train_acc", "test_acc",
                                               "epoch_time_s"].index(k) if k in ("epoch", "lr", "train_loss",
                                                                                  "train_acc", "test_acc",
                                                                                  "epoch_time_s") else 99)
    write_csv(RAW / "histories.csv", hcols, hists)
    write_csv(RAW / "jobs.csv", ["slug", "job_id", "platform", "gpu", "smoke", "code_version", "runs_done",
                                 "gpu_h_runs", "span_h", "summary_wall_h", "first_start", "last_finish", "counts"],
              jobs)
    masks_95(runs)
    # paired per-seed differences (FT-large/FT-rewind-160 vs. Scratch-B/Scratch-E) from the runs just written
    import pandas as pd
    from _results import paired_differences
    pdiff = paired_differences(pd.read_csv(RAW / "runs.csv"))
    pdiff.to_csv(RAW / "paired_differences.csv", index=False)
    msg = f"; paired_differences.csv {len(pdiff)} rows"
    if deploy_src:
        shutil.copy2(deploy_src / "deploy.csv", RAW / "deploy.csv")
        if (deploy_src / "latency_raw.csv").is_file():
            shutil.copy2(deploy_src / "latency_raw.csv", RAW / "deploy_latency_raw.csv")
        msg += f"; deploy.csv from {deploy_src.name}"
        cross = deploy_crosscheck(deploy_src, [r for r in deploy_all if r != deploy_src])
        if cross is not None:
            cross.to_csv(RAW / "deploy_crosscheck.csv", index=False)
            msg += f"; deploy_crosscheck.csv {len(cross)} rows ({cross['job_other'].nunique()} other sweep(s))"
    print(f"runs.csv {len(runs)} runs; histories.csv {len(hists)} rows; jobs.csv {len(jobs)} jobs{msg}")


if __name__ == "__main__":
    main()
