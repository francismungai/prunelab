"""results/raw/ -> results/tables/T1..T6 (.csv, .md, .tex).

Accuracy cells are mean ± half-range over 3 seeds, half-range = (max − min) / 2, 2 decimals; never called a
standard deviation. Nothing is bolded (3 seeds, no significance). Global 95% unstructured cells (layer collapse) show
per-seed values instead of a mean ± half-range that would mix collapsed and healthy seeds.
"""
from __future__ import annotations

import pandas as pd

from _results import (COND_LABEL, COND_ORDER, PM, PM_DEF, PRIOR_BASELINE, by_cell, baseline_stats, cpu_name, deploy,
                      jobs, masks_95, pm, runs, write_table)

ACC = f"Test acc. (%), {PM}"
COLLAPSE_NOTE = ("† Layer collapse: global magnitude pruning at 95% leaves only 1–10 channels connected to the "
                 "classifier (`raw/masks_95.csv`); seeds disagree by tens of points, so per-seed values (s0 / s1 / s2) "
                 "are shown instead of a mean ± half-range.")
FTRW_NOTE = ("FT-rewind-160 (post-hoc follow-up, not pre-registered): the inherited pruned weights trained for 160 "
             "epochs with exactly the Scratch-E schedule (LR 0.1, ×0.1 at epochs 80 and 120).")
MAC_NOTE = ("Effective MACs = Σ layer MACs × layer density. This cost is theoretical: dense hardware runs a sparse "
            "model at full cost, so effective-MAC savings are not real training or inference savings.")


def _sel(df: pd.DataFrame, kind: str, ratio: int, cond: str) -> pd.DataFrame:
    return df[(df["type"] == kind) & (df["ratio"] == ratio) & (df["condition"] == cond)].sort_values("seed")


def _epochs(df: pd.DataFrame, kind: str, ratio: int, cond: str) -> str:
    e = sorted(set(_sel(df, kind, ratio, cond)["epochs"]))
    return "/".join(str(int(x)) for x in e)


def _mean(df: pd.DataFrame, kind: str, ratio: int, cond: str, col: str) -> float:
    return _sel(df, kind, ratio, cond)[col].mean()


def _per_seed(vals) -> str:
    return " / ".join(f"{v:.2f}" for v in vals)


def _macs_full(df: pd.DataFrame) -> float:
    return float(df[df["type"] == "base"]["macs_dense"].iloc[0])


def scratch_b_budget(df: pd.DataFrame, kind: str, ratio: int) -> tuple[int, int, float]:
    """(capped epochs, uncapped epochs, fraction of the matched budget), recomputed from the stored MACs:
    uncapped = round_half_up(160 × MACs_full / MACs_pruned) (schedules.scratch_b_epochs); fraction = capped / uncapped."""
    g = _sel(df, kind, ratio, "scrB")
    col = "macs_dense" if kind == "st" else "macs_effective"
    unc = int(160 * _macs_full(df) / g[col].mean() + 0.5)
    cap = int(g["epochs"].max())
    return cap, unc, cap / unc


def t1_t2(df: pd.DataFrame) -> list[str]:
    base = baseline_stats(df)
    out = []
    for kind, name, title, label in (
            ("st", "T1_structured", "Structured (filter) pruning of VGG-16 on CIFAR-10", "tab:structured"),
            ("un", "T2_unstructured", "Unstructured (global weight magnitude) pruning of VGG-16 on CIFAR-10",
             "tab:unstructured")):
        cells = by_cell(df, kind)
        rows = []
        for r in cells.itertuples():
            g = _sel(df, kind, r.ratio, r.condition)
            collapse = kind == "un" and r.ratio == 95
            row = {("Filters removed (%)" if kind == "st" else "Sparsity (%)"): r.ratio,
                   "Condition": COND_LABEL[r.condition],
                   "Epochs": _epochs(df, kind, r.ratio, r.condition),
                   ACC: (f"† per seed {_per_seed(g['acc_fp32'])}" if collapse else pm(r.mean, r.half_range)),
                   "Δ vs. baseline": "–" if collapse else f"{r.mean - base['mean']:+.2f}",
                   "Seeds": r.n}
            if kind == "st":
                row["Params (M)"] = f"{_mean(df, kind, r.ratio, r.condition, 'params') / 1e6:.2f}"
                row["MACs (M)"] = f"{_mean(df, kind, r.ratio, r.condition, 'macs_dense') / 1e6:.1f}"
                if r.condition == "scrB":
                    cap, unc, frac = scratch_b_budget(df, kind, r.ratio)
                    row["Scratch-B uncapped epochs / share of matched budget"] = f"{unc} / {frac * 100:.0f}%"
                else:
                    row["Scratch-B uncapped epochs / share of matched budget"] = ""
            else:
                row["Non-zero params (M)"] = f"{_mean(df, kind, r.ratio, r.condition, 'nnz_params') / 1e6:.2f}"
                row["Eff. MACs (M)"] = f"{_mean(df, kind, r.ratio, r.condition, 'macs_effective') / 1e6:.1f}"
                row["Per seed (s0 / s1 / s2)"] = _per_seed(g["acc_fp32"])
            rows.append(row)
        cap = (f"{title}. Final-epoch test accuracy measured on the GPU at the end of training, {PM_DEF}. Baseline "
               f"{base['mean']:.2f} ± {base['half_range']:.2f}% (14.72 M params, 314.2 M MACs).")
        notes = []
        if kind == "st":
            budgets = [scratch_b_budget(df, "st", r) for r in sorted(cells["ratio"].unique())]
            cap += (" Scratch-B epochs = min(round(160 × MACs_full / MACs_pruned), 320); the 320-epoch cap gives "
                    + ", ".join(f"{r}%: {u} uncapped epochs → {f * 100:.0f}% of a matched budget"
                                for r, (_, u, f) in zip(sorted(cells["ratio"].unique()), budgets)) + ".")
            if "ftrw160" in set(cells["condition"]):
                notes.append(FTRW_NOTE)
        else:
            cap += (" Scratch-B epochs are computed from the effective MACs of each seed's own mask, which differ "
                    "slightly between seeds (hence 283/284 epochs at 80%). " + MAC_NOTE)
            notes += [COLLAPSE_NOTE, "Scratch-B epochs differ between seeds because each seed's mask gives slightly "
                      "different effective MACs (e.g. 283/284 at 80%). " + MAC_NOTE]
        out += write_table(pd.DataFrame(rows), name, cap, label, notes=notes)
    return out


def _versions(df: pd.DataFrame, dep: pd.DataFrame) -> tuple[str, str, str]:
    """Training torch (from each run's meta.json via runs.csv), deploy torch (from the CPU sweep), GPU name(s)."""
    tr = sorted(set(df["torch"].dropna().astype(str)))
    gpus = sorted(set(df["gpu"].dropna().astype(str)) - {""})
    dp = sorted(set(dep["torch"].dropna().astype(str)))
    return ", ".join(tr), ", ".join(dp), ", ".join(gpus)


def t3(df: pd.DataFrame, dep: pd.DataFrame | None) -> list[str]:
    if dep is None:
        return []
    meta = df.set_index("run_id")[["type", "ratio", "condition", "seed", "acc_fp32"]].rename(
        columns={"acc_fp32": "acc_gpu"})
    d = dep.drop(columns=["acc_fp32"], errors="ignore").join(meta, on="run_id")
    per_run = d.groupby("run_id").agg(type=("type", "first"), ratio=("ratio", "first"), seed=("seed", "first"),
                                      condition=("condition", "first"), acc_gpu=("acc_gpu", "first"),
                                      acc_fp32=("acc_fp32_cpu", "first"),
                                      acc_int8=("acc_int8", "first"), size_fp32=("size_fp32", "first"),
                                      size_int8=("size_int8", "first"), size_int8_gz=("size_int8_gz", "first"),
                                      lat32=("lat_fp32_med", "mean"), lat8=("lat_int8_med", "mean")).reset_index()
    base8 = per_run[per_run["type"] == "base"]["lat8"].mean()
    rows = []
    order = {"base": 0, "st": 1, "un": 2, "ul": 3}
    cond_o = {"base": -1, **{c: i for i, c in enumerate(COND_ORDER)}}
    kind_label = {"base": "baseline", "st": "structured", "un": "unstructured, global",
                  "ul": "unstructured, layer-wise (ext.)"}
    for (kind, ratio, cond), g in sorted(per_run.groupby(["type", "ratio", "condition"]),
                                         key=lambda kv: (order[kv[0][0]], kv[0][1], cond_o[kv[0][2]])):
        g = g.sort_values("seed")
        collapse = kind == "un" and int(ratio) == 95
        acc = (lambda col: f"† {_per_seed(g[col])}") if collapse else \
            (lambda col: pm(g[col].mean(), (g[col].max() - g[col].min()) / 2))
        rows.append({"Type": kind_label[kind] + (" †" if collapse else ""),
                     "Ratio (%)": int(ratio) if kind != "base" else "–", "Condition": COND_LABEL[cond],
                     f"Acc. FP32 on CPU (%), {PM}": acc("acc_fp32"),
                     f"Acc. INT8 (%), {PM}": acc("acc_int8"),
                     "Size FP32 (MB)": f"{g['size_fp32'].mean() / 1e6:.1f}",
                     "Size INT8 (MB)": f"{g['size_int8'].mean() / 1e6:.1f}",
                     "INT8 gzip (MB)": f"{g['size_int8_gz'].mean() / 1e6:.2f}",
                     "Latency FP32 (ms)": f"{g['lat32'].mean():.2f}", "Latency INT8 (ms)": f"{g['lat8'].mean():.2f}",
                     "INT8 speed-up vs. baseline": f"{base8 / g['lat8'].mean():.2f}×", "Seeds": len(g)})
    thr = int(dep["threads"].iloc[0])
    cpu = cpu_name(dep)
    n_pass = dep["pass"].nunique()
    job = str(dep["job"].iloc[0]) if "job" in dep else "the CPU sweep"
    tr_torch, dp_torch, gpus = _versions(df, dep)
    healthy = per_run[~((per_run["type"] == "un") & (per_run["ratio"] == 95))]
    coll = per_run[(per_run["type"] == "un") & (per_run["ratio"] == 95)]
    dmax = (healthy["acc_fp32"] - healthy["acc_gpu"]).abs().max()
    dmax_c = (coll["acc_fp32"] - coll["acc_gpu"]).abs().max() if len(coll) else float("nan")
    cap = (f"Deployment on CPU ({cpu}, {thr} thread, batch 1; Kaggle CPU kernel, job {job}, all models in one "
           f"session): FX static INT8 post-training quantization (x86 engine, 32 calibration batches). Latency = "
           f"median of 500 timed runs after 100 warm-up runs, averaged over seeds and {n_pass} shuffled passes. "
           f"Accuracies are {PM_DEF}. Unstructured models are stored and run dense. Absolute latencies and the "
           f"INT8-over-FP32 gain depend on the CPU Kaggle assigns; speed-ups relative to the baseline do not "
           f"(`raw/deploy_crosscheck.csv`).")
    notes = [f"Accuracy sources: Tables T1, T2, T4 and T6 report FP32 test accuracy measured on the GPU at the end of "
             f"training ({gpus}, fp16 autocast, torch {tr_torch}); this table re-evaluates every final model on the "
             f"CPU in FP32 and INT8 (torch {dp_torch}). The two FP32 values differ by at most {dmax:.2f} points for "
             f"models without layer collapse"
             + (f" and by up to {dmax_c:.2f} points for the collapsed global-95% models." if len(coll) else "."),
             COLLAPSE_NOTE.replace("(s0 / s1 / s2)", "(s0 / s1 / s2, FP32 and INT8)")]
    if "ftrw160" in set(per_run["condition"]):
        notes.append(FTRW_NOTE)
    return write_table(pd.DataFrame(rows), "T3_deployment", cap, "tab:deployment", "lllrrrrrrrrr", notes=notes)


def t6(df: pd.DataFrame, masks: pd.DataFrame | None) -> list[str]:
    """Extension: 95% unstructured, global vs layer-wise magnitude pruning, per seed. FT-rewind-160 has no
    global counterpart and is not included."""
    ul = df[df["type"] == "ul"]
    if ul.empty:
        return []
    un = df[(df["type"] == "un") & (df["ratio"] == 95)]
    ch = {} if masks is None else {(r.type, int(r.seed)): int(r.informative_into_classifier)
                                    for r in masks.itertuples()}
    rows = []
    g_col, l_col = "Global (%) †", f"Layer-wise (%), all-seeds row: {PM}"
    for cond in [c for c in COND_ORDER if c != "ftrw160" and (c in set(ul["condition"]) or c in set(un["condition"]))]:
        g_un = un[un["condition"] == cond].set_index("seed")["acc_fp32"]
        g_ul = ul[ul["condition"] == cond].set_index("seed")["acc_fp32"]
        for s in sorted(set(g_un.index) | set(g_ul.index)):
            a, b = g_un.get(s), g_ul.get(s)
            rows.append({"Condition": COND_LABEL[cond], "Seed": int(s),
                         g_col: f"{a:.2f}" if a is not None else "–",
                         l_col: f"{b:.2f}" if b is not None else "–",
                         "Layer-wise − global": f"{b - a:+.2f}" if a is not None and b is not None else "–",
                         "Channels into classifier (global / layer-wise)":
                             f"{ch.get(('un', int(s)), '–')} / {ch.get(('ul', int(s)), '–')}"})
        rows.append({"Condition": COND_LABEL[cond], "Seed": "all",
                     g_col: "† per seed above",
                     l_col: pm(g_ul.mean(), (g_ul.max() - g_ul.min()) / 2) if len(g_ul) else "pending",
                     "Layer-wise − global": "", "Channels into classifier (global / layer-wise)": ""})
    base = baseline_stats(df)
    cap = ("Extension (not in the pre-registered protocol): 95% unstructured sparsity with global magnitude pruning "
           "(as in Table 2) vs. layer-wise magnitude pruning (every conv and linear layer keeps 5% of its own weights), "
           "same seeds, conditions and hyper-parameters (Scratch-B layer-wise is a post-hoc follow-up). Channels into "
           "classifier = channels of the last conv layer still connected to the input through unpruned weights (from "
           f"the masks; one mask per seed, shared by all conditions). GPU training-time FP32 accuracy; the all-seeds "
           f"row is {PM_DEF}. Baseline {base['mean']:.2f}%.")
    return write_table(pd.DataFrame(rows), "T6_layerwise_vs_global_95", cap, "tab:layerwise", "lrrrrr",
                       notes=[COLLAPSE_NOTE.replace("(s0 / s1 / s2) are shown", "are shown (one row per seed)")])


def t4(df: pd.DataFrame) -> list[str]:
    b = df[df["type"] == "base"].sort_values("seed")
    rows = [{"Seed": int(r.seed), "Test acc. (%)": f"{r.acc_fp32:.2f}", "Epochs": int(r.epochs),
             "Train time (min)": f"{r.wall_time_s / 60:.1f}", "GPU": r.gpu} for r in b.itertuples()]
    s = baseline_stats(df)
    rows.append({"Seed": PM, "Test acc. (%)": pm(s["mean"], s["half_range"]), "Epochs": "", "Train time (min)": "",
                 "GPU": ""})
    rows.append({"Seed": "prior work", "Test acc. (%)": f"≈{PRIOR_BASELINE}", "Epochs": "", "Train time (min)": "",
                 "GPU": ""})
    return write_table(pd.DataFrame(rows), "T4_baselines",
                       f"Unpruned VGG-16 (BN) baselines on CIFAR-10, final-epoch test accuracy measured on the GPU at "
                       f"the end of training; summary row = {PM_DEF}.", "tab:baselines", "lrrrl")


def t5(jb: pd.DataFrame) -> list[str]:
    rows = []
    for r in jb.itertuples():
        cpu = r.platform == "kaggle-cpu"
        rows.append({"Job": r.job_id, "Output": r.slug, "Platform": r.platform,
                     "Hardware": r.gpu if isinstance(r.gpu, str) and r.gpu else ("CPU" if cpu else "–"),
                     "Smoke": "yes" if r.smoke else "", "Runs DONE": "—" if cpu else int(r.runs_done),
                     "Run hours": "—" if cpu else f"{r.gpu_h_runs:.2f}",
                     "Wall hours": f"{(r.span_h if pd.notna(r.span_h) else r.summary_wall_h):.2f}"})
    tot = jb[~jb["smoke"] & (jb["platform"] != "kaggle-cpu")]
    rows.append({"Job": "total GPU (non-smoke)", "Output": "", "Platform": "", "Hardware": "", "Smoke": "",
                 "Runs DONE": int(tot["runs_done"].sum()), "Run hours": f"{tot['gpu_h_runs'].sum():.2f}",
                 "Wall hours": f"{tot['span_h'].fillna(tot['summary_wall_h']).sum():.2f}"})
    return write_table(pd.DataFrame(rows), "T5_compute",
                       "Compute used per job. Run hours = summed per-run training wall time; wall hours = first run "
                       "start to last run end (smoke jobs and the CPU deployment jobs C01–C03: whole job). CPU jobs "
                       "train nothing (Runs DONE —); they evaluate and time the trained models. The total counts GPU "
                       "training jobs only.", "tab:compute", "llllcrrr")


def main() -> None:
    df = runs()
    paths = t1_t2(df) + t3(df, deploy()) + t4(df) + t5(jobs()) + t6(df, masks_95())
    print(f"{len(paths)} table files written" + ("" if deploy() is not None else " (T3 waits for deploy.csv)"))


if __name__ == "__main__":
    main()
