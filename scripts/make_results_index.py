"""results/ -> results/README.md (index of every table/figure) and results/summary.md (findings with numbers).

Both are generated from results/raw/*.csv; do not edit them by hand.
Decision rules: primary = paired sign rule (a difference is "consistent across all three seeds" if all 3 paired
per-seed differences have the same sign; |mean| < PRACTICAL_TIE is a practical tie anyway); secondary, more
conservative = seed-range overlap. Neither is a significance test (n = 3: sign-test p ≥ 0.25).
"""
from __future__ import annotations

import re
import sys

import pandas as pd

from _results import (COLLAPSE_CH, COND_LABEL, COND_ORDER, FIGURES, PAIRED, PM, PM_DEF, PRACTICAL_TIE, PRIOR_BASELINE,
                      RESULTS, ROOT, SIGN_TEST_P, TABLES, baseline_stats, cpu_name, deploy, histories, jobs, masks_95,
                      paired, ranges_overlap, runs, sign_summary)

sys.path.insert(0, str(ROOT / "src"))
from prunelab import config as C  # noqa: E402

TYPE_WORD = {"st": "structured", "un": "unstructured", "ul": "unstructured layer-wise (extension)"}
CELL_WORD = {"st": "structured", "un": "unstructured", "ul": "layer-wise"}
UNIT = {"st": "% of filters removed", "un": "% weight sparsity"}
PAIRS = [("scrB", "ftlarge"), ("scrB", "ftsmall"), ("scrE", "ftlarge"), ("scrE", "ftsmall"), ("ftlarge", "ftsmall"),
         ("ftrw160", "scrE"), ("ftrw160", "scrB"), ("ftrw160", "ftlarge")]
COLLAPSE_ACC = 80.0
MAC_CAVEAT = ("Compute for unstructured models is counted in effective MACs (Σ layer MACs × layer density). That is a "
              "theoretical cost: dense hardware (the L4 GPU here, and the CPU in the deployment sweep) runs a sparse "
              "model at full cost, so effective-MAC savings are not real training savings, and the unstructured "
              "Scratch-B budget is matched only on paper.")
TRAIN_HW = "trained on NVIDIA L4 (Colab, fp16 autocast)"
STATS_NOTE = (f"With n = 3 seeds no difference can be statistically significant: a two-sided sign test gives "
              f"p = {SIGN_TEST_P:.2f} even when all three seeds agree. \"Consistent across all three seeds\" (3/3 paired "
              f"differences with the same sign) is the primary rule; seed-range overlap is a secondary, "
              f"more conservative check. Effects are reported as paired mean differences with the per-seed values and "
              f"compared with the seed half-range of the two conditions. Differences with |mean| < {PRACTICAL_TIE} "
              f"points (about 0.1 points or less) are practical ties even when consistent; 0.01 points is one test "
              f"image of 10,000.")


def cpu_setup(dep: pd.DataFrame | None) -> str:
    if dep is None:
        return "CPU latency on a Kaggle CPU kernel (pending)"
    thr = int(dep["threads"].iloc[0])
    return (f"CPU latency on Kaggle job {dep['job'].iloc[0]} ({cpu_name(dep)}, {thr} thread{'s' if thr > 1 else ''}, "
            f"batch 1, median of 500 timed runs after 100 warm-up runs, {dep['pass'].nunique()} passes)")


def pdiff(df: pd.DataFrame, a: str, b: str, kind: str, ratio: int) -> pd.Series | None:
    """Per-seed paired difference acc(a) − acc(b) in one cell (same seed = same baseline, mask and data order)."""
    g = df[(df["type"] == kind) & (df["ratio"] == ratio)]
    piv = g.pivot_table(index="seed", columns="condition", values="acc_fp32")
    if a not in piv.columns or b not in piv.columns:
        return None
    d = (piv[a] - piv[b]).dropna().sort_index()
    return d if len(d) else None


def sg(v: float) -> str:
    """Signed number with a true minus sign."""
    return f"{v:+.2f}".replace("-", "−")


def sg1(v: float) -> str:
    return f"{v:+.1f}".replace("-", "−")


def seeds_txt(d: pd.Series) -> str:
    return " / ".join(sg(v) for v in d)


def half_range(df: pd.DataFrame, kind: str, ratio: int, conds) -> float:
    """Largest seed half-range of the given conditions' accuracies in one cell."""
    hr = [(c["max"] - c["min"]) / 2 for c in (cell(df, kind, ratio, k) for k in conds) if c]
    return max(hr) if hr else float("nan")


def consistency(d: pd.Series) -> str:
    s = sign_summary(d)
    if s["verdict"] == "mixed":
        return f"sign flips across seeds ({s['n_pos']} of {s['n']} positive): a tie"
    word = "consistent across all three seeds" if s["n"] == 3 else f"same sign on all {s['n']} seeds"
    if abs(s["mean"]) < PRACTICAL_TIE:
        word += f", but |mean| < {PRACTICAL_TIE}: a practical tie"
    return word


def cell(df, kind, ratio, cond):
    g = df[(df["type"] == kind) & (df["ratio"] == ratio) & (df["condition"] == cond)]["acc_fp32"]
    return None if g.empty else {"mean": g.mean(), "min": g.min(), "max": g.max(), "n": len(g), "vals": list(g)}


def fmt(c) -> str:
    return f"{c['mean']:.2f}% [{c['min']:.2f}–{c['max']:.2f}, n={c['n']}]"


def compare(a_name, a, b_name, b) -> str:
    """Secondary rule only: seed-range overlap of the two conditions."""
    d = a["mean"] - b["mean"]
    if ranges_overlap((a["min"], a["max"]), (b["min"], b["max"])):
        return f"{COND_LABEL[a_name]} vs. {COND_LABEL[b_name]}: seed ranges overlap (Δ {d:+.2f})"
    better, worse = (a_name, b_name) if d > 0 else (b_name, a_name)
    return f"{COND_LABEL[better]} > {COND_LABEL[worse]} by {abs(d):.2f} points, seed ranges separate"


def layerwise_section(df: pd.DataFrame) -> list[str]:
    """Extension: 95% global vs layer-wise magnitude pruning, paired by seed."""
    ul = df[df["type"] == "ul"]
    if ul.empty:
        return []
    un = df[(df["type"] == "un") & (df["ratio"] == 95)]
    mk = masks_95()
    out = ["## Extension: layer-wise vs. global magnitude pruning at 95% (not in the protocol)", "",
           "Same seeds, conditions and hyper-parameters; layer-wise pruning removes 95% of the weights of every conv "
           "and linear layer separately instead of using one global threshold.", ""]
    if mk is not None:
        ch = mk.set_index(["type", "seed"])["informative_into_classifier"]
        seeds = sorted(set(mk["seed"]))
        out.append("- Channels of the last conv layer still connected to the input (into the classifier), "
                   + "; ".join(f"seed {s}: global {ch.get(('un', s), '–')} vs. layer-wise {ch.get(('ul', s), '–')}"
                               for s in seeds) + ".")
    n_low = {k: int((g["acc_fp32"] < COLLAPSE_ACC).sum()) for k, g in (("un", un[un["condition"].isin(
        set(ul["condition"]))]), ("ul", ul))}
    out.append(f"- Runs below {COLLAPSE_ACC:.0f}%: global {n_low['un']} of "
               f"{len(un[un['condition'].isin(set(ul['condition']))])}, layer-wise {n_low['ul']} of {len(ul)}.")
    for cond in [c for c in COND_ORDER if c in set(ul["condition"])]:
        a = un[un["condition"] == cond].set_index("seed")["acc_fp32"]
        b = ul[ul["condition"] == cond].set_index("seed")["acc_fp32"]
        cb = cell(df, "ul", 95, cond)
        common = sorted(set(a.index) & set(b.index))
        out.append(f"- {COND_LABEL[cond]}: layer-wise {fmt(cb)}"
                   + ("; per seed (global → layer-wise) " + ", ".join(f"s{s} {a[s]:.2f} → {b[s]:.2f}" for s in common)
                      if common else " (no global counterpart)") + ".")
    cells = {c: cell(df, "ul", 95, c) for c in COND_ORDER}
    cells = {c: v for c, v in cells.items() if v}
    pairs = [f"  - {compare(x, cells[x], y, cells[y])}" for x, y in PAIRS if x in cells and y in cells]
    if pairs:
        out += ["- Recovery methods compared at 95% layer-wise (no collapse, so the comparison is meaningful; "
                "seed-range rule):"] + pairs
    if "scrB" in cells and "scrE" in cells:
        unc = ul[ul["condition"] == "scrB"]["epochs_uncapped"]
        unc_txt = f"{int(unc.iloc[0]):,}" if len(unc) and pd.notna(unc.iloc[0]) else "?"
        out.append(f"- Read layer-wise 95% primarily through FT-rewind-160 vs. Scratch-E (same 160-epoch schedule). "
                   f"Scratch-B is supporting evidence only: its matched-budget epoch count ({unc_txt}, from effective "
                   f"MACs) is theoretical, because dense hardware runs the sparse model at full cost; it was capped at "
                   f"320, and doubling scratch training from 160 to 320 epochs gained only "
                   f"{cells['scrB']['mean'] - cells['scrE']['mean']:+.2f} points.")
    return out + [""]


def _cell_name(kind: str, ratio: int) -> str:
    return f"{CELL_WORD[kind]} {int(ratio)}%"


def paired_section(df: pd.DataFrame) -> list[str]:
    """Per-seed paired differences with sign consistency over the 3 seeds (`raw/paired_differences.csv`)."""
    p = paired()
    if p is None or p.empty:
        return []
    out = ["## Paired per-seed differences", "",
           "Each seed shares its baseline, pruned cell (mask / inherited weights) and data order across conditions, "
           "so conditions are compared seed by seed (`raw/paired_differences.csv`); \"seed half-range\" below is the "
           "larger half-range of the two conditions' accuracies. " + STATS_NOTE + " Global 95% (layer collapse) is listed for completeness but not "
           "interpreted.", ""]
    order = {"st": 0, "un": 1, "ul": 2}
    cells = sorted({(k, int(r)) for k, r in zip(p["type"], p["ratio"])}, key=lambda kr: (order[kr[0]], kr[1]))
    verdicts: dict = {}
    for a, b in PAIRED:
        sub = p[(p["a"] == a) & (p["b"] == b)]
        if sub.empty:
            continue
        parts = []
        for kind, ratio in cells:
            g = sub[(sub["type"] == kind) & (sub["ratio"] == ratio)].sort_values("seed")
            if g.empty:
                continue
            s = sign_summary(g["diff"])
            collapse = kind == "un" and ratio == 95
            word = "collapse, not interpreted" if collapse else consistency(g["diff"])
            hr = half_range(df, kind, ratio, (a, b))
            parts.append(f"  - {_cell_name(kind, ratio)}: mean {sg(s['mean'])} (per seed {seeds_txt(g['diff'])}; "
                         f"{word}" + ("" if collapse else f"; seed half-range ≤ {hr:.2f}") + ")")
            if not collapse:
                verdicts[(a, b, kind, ratio)] = s
        out += [f"- {COND_LABEL[a]} − {COND_LABEL[b]} (positive = {COND_LABEL[a]} better):"] + parts
    out.append("")

    def where(a, b, verdict, practical=False):
        return [_cell_name(k, r) for (x, y, k, r), s in verdicts.items()
                if (x, y) == (a, b) and s["verdict"] == verdict and (abs(s["mean"]) < PRACTICAL_TIE) == practical]

    def tie_words(a, b):
        return [f"{_cell_name(k, r)} ({s['n_pos']} of {s['n']} seeds positive)"
                for (x, y, k, r), s in verdicts.items() if (x, y) == (a, b) and s["verdict"] == "mixed"]

    reading = []
    for a, b in PAIRED:
        if not any(k[:2] == (a, b) for k in verdicts):
            continue
        pos, neg = where(a, b, "positive"), where(a, b, "negative")
        prac = where(a, b, "positive", True) + where(a, b, "negative", True)
        ties = tie_words(a, b)
        bits = []
        if pos:
            bits.append(f"{COND_LABEL[a]} better, consistent across all three seeds, at {', '.join(pos)}")
        if neg:
            bits.append(f"{COND_LABEL[b]} better, consistent across all three seeds, at {', '.join(neg)}")
        if prac:
            bits.append(f"consistent sign but a practical tie (|mean| < {PRACTICAL_TIE}) at {', '.join(prac)}")
        if ties:
            bits.append(f"tie (sign flips) at {', '.join(ties)}")
        reading.append(f"{COND_LABEL[a]} − {COND_LABEL[b]}: " + "; ".join(bits) + ".")
    if reading:
        out += ["By pair:", ""] + [f"- {r}" for r in reading] + [""]
    # where the primary paired sign rule and the secondary seed-range rule disagree
    dis = []
    for (a, b, kind, ratio), s in verdicts.items():
        ca, cb = cell(df, kind, ratio, a), cell(df, kind, ratio, b)
        if not ca or not cb:
            continue
        overlap = ranges_overlap((ca["min"], ca["max"]), (cb["min"], cb["max"]))
        if overlap and s["verdict"] != "mixed":
            dis.append(f"{COND_LABEL[a]} vs. {COND_LABEL[b]} at {_cell_name(kind, ratio)}: paired difference "
                       f"{sg(s['mean'])} has the same sign on all seeds ({s['verdict']}), but the seed ranges overlap")
        elif not overlap and s["verdict"] == "mixed":
            dis.append(f"{COND_LABEL[a]} vs. {COND_LABEL[b]} at {_cell_name(kind, ratio)}: seed ranges separate but "
                       "the paired sign flips across seeds")
    if dis:
        out += [f"The two rules disagree in {len(dis)} cells, where the sign rule gives a direction and the range rule "
                "gives a tie:", ""] + [f"- {d}" for d in dis] + [""]
    return out


def deploy_levels(df: pd.DataFrame, dep: pd.DataFrame) -> pd.DataFrame:
    """Mean latency / size per (type, ratio) over all models and passes of the chosen deploy sweep."""
    d = dep.merge(df[["run_id", "type", "ratio"]], on="run_id", how="left")
    per = d.groupby("run_id").agg(type=("type", "first"), ratio=("ratio", "first"), lat8=("lat_int8_med", "mean"),
                                  lat32=("lat_fp32_med", "mean"), raw8=("size_int8", "first"),
                                  gz8=("size_int8_gz", "first"))
    return per.groupby(["type", "ratio"]).mean()


def main_conclusions(df: pd.DataFrame, dep: pd.DataFrame | None) -> list[str]:
    """The paper's headline claims, each with the numbers that support it (all computed from results/raw/)."""
    out = ["## Main conclusions", ""]
    ratios = (30, 50, 70)

    def m(d):
        return sg(d.mean())

    # 1. Liu et al. protocol: small-LR fine-tuning vs. scratch
    de = [pdiff(df, "scrE", "ftsmall", "st", r) for r in ratios]
    db = [pdiff(df, "scrB", "ftsmall", "st", r) for r in ratios]
    if all(x is not None for x in de + db):
        allpos = all(sign_summary(x)["verdict"] == "positive" for x in de + db)
        out.append(
            f"1. Under Liu et al.'s small-LR protocol, training from scratch beats fine-tuning at every structured "
            f"ratio, so the 2019 result reproduces. FT-small ({C.FT_EPOCHS} epochs at constant LR {C.FTSMALL_LR}) "
            f"vs. scratch at 30 / 50 / 70% of filters removed: Scratch-E − FT-small = "
            + " / ".join(m(x) for x in de) + " points, Scratch-B − FT-small = " + " / ".join(m(x) for x in db)
            + (" points, consistent across all three seeds in all six cells." if allpos else
               " points (not consistent across seeds in every cell)."))
    # 2. Identical 160-epoch schedule: FT-rewind-160 vs. Scratch-E (only the starting weights differ)
    dr = {r: pdiff(df, "ftrw160", "scrE", "st", r) for r in ratios}
    if all(v is not None for v in dr.values()):
        hr = max(half_range(df, "st", r, ("ftrw160", "scrE")) for r in ratios)
        out.append(
            "2. With an identical 160-epoch schedule, inherited weights help at moderate structured pruning but not "
            "at heavy structured pruning (FT-rewind-160, post-hoc, vs. Scratch-E: same step schedule, only the "
            f"starting weights differ). 30%: {m(dr[30])} (per seed {seeds_txt(dr[30])}; {consistency(dr[30])}); "
            f"50%: {m(dr[50])} ({seeds_txt(dr[50])}; {consistency(dr[50])}); 70%: {m(dr[70])} "
            f"({seeds_txt(dr[70])}; {consistency(dr[70])} in the negative direction: no benefit). Largest seed half-range of the two "
            f"conditions in these cells: {hr:.2f} points.")
    # 3. Layer-wise 95%: inherited weights help clearly
    re_, rb = pdiff(df, "ftrw160", "scrE", "ul", 95), pdiff(df, "ftrw160", "scrB", "ul", 95)
    if re_ is not None and rb is not None:
        hr = half_range(df, "ul", 95, ("ftrw160", "scrE", "scrB"))
        e, b = cell(df, "ul", 95, "scrE"), cell(df, "ul", 95, "scrB")
        unc = df[(df["type"] == "ul") & (df["ratio"] == 95) & (df["condition"] == "scrB")]["epochs_uncapped"]
        unc_txt = f"{int(unc.iloc[0]):,}" if len(unc) and pd.notna(unc.iloc[0]) else "far more than 320"
        out.append(
            "3. Under fine-grained (layer-wise) 95% pruning, inherited weights help clearly. FT-rewind-160 − "
            f"Scratch-E = {m(re_)} (per seed {seeds_txt(re_)}; {consistency(re_)}), the primary, schedule-matched "
            f"comparison; FT-rewind-160 − Scratch-B = {m(rb)} ({seeds_txt(rb)}; {consistency(rb)}) as supporting "
            f"evidence. Both are well above the seed half-ranges (≤ {hr:.2f}). Scratch-B's matched budget would be "
            f"{unc_txt} epochs, a theoretical number (dense hardware runs the sparse model at full cost); it got the "
            f"320-epoch cap, and doubling scratch training from 160 to 320 epochs gained only "
            f"{sg(b['mean'] - e['mean'])} points here.")
    # 4. Scratch-B at structured ratios
    better, ties, wins = [], [], []
    seq = {}
    for c in ("ftlarge", "ftrw160"):
        ds = {r: pdiff(df, c, "scrB", "st", r) for r in ratios}
        if any(d is None for d in ds.values()):
            continue
        seq[c] = " / ".join(sg(d.mean()) for d in ds.values())
        for r, d in ds.items():
            sm = sign_summary(d)
            name = f"{COND_LABEL[c]} at {r}%"
            if abs(sm["mean"]) < PRACTICAL_TIE and sm["verdict"] != "mixed":
                ties.append(f"{name}: {sg(sm['mean'])}, consistent sign but |mean| < {PRACTICAL_TIE}, a practical tie")
            elif sm["verdict"] == "mixed":
                ties.append(f"{name}: {sg(sm['mean'])}, sign flips across seeds")
            elif sm["verdict"] == "negative":
                better.append(name)
            else:
                wins.append(name)
    if seq:
        c50 = {c: cell(df, "st", 50, c) for c in COND_ORDER}
        best50 = max((c for c in c50 if c50[c]), key=lambda c: c50[c]["mean"])
        out.append(
            "4. Given twice the epochs, training from scratch (Scratch-B, 320 epochs) "
            + ("wins or ties at every structured ratio. " if not wins else "does not always win. ")
            + "Paired differences vs. Scratch-B at 30 / 50 / 70%: "
            + "; ".join(f"{COND_LABEL[c]} {v}" for c, v in seq.items()) + ". "
            + f"Scratch-B is better on all three seeds in {len(better)} of {len(better) + len(ties) + len(wins)} "
            f"cells ({', '.join(better)}); the others are ties ({'; '.join(ties)})"
            + (f"; inherited weights win at {', '.join(wins)}" if wins else "") + "."
            + (f" At 50% {COND_LABEL[best50]} has the highest mean ({c50[best50]['mean']:.2f}% vs. "
               f"{c50['scrB']['mean']:.2f}%), but it is a tie with Scratch-B." if best50 != "scrB" else ""))
    # 5. FT-large: close to Scratch-B with 8x fewer epochs
    gaps = [pdiff(df, "ftlarge", "scrB", k, r) for k, rs in (("st", ratios), ("un", (50, 80))) for r in rs]
    gaps = [g.mean() for g in gaps if g is not None]
    if gaps:
        ep_ratio = 320 // C.FT_EPOCHS
        out.append(
            f"5. Short large-LR fine-tuning (FT-large: {C.FT_EPOCHS} epochs of one-cycle, peak LR "
            f"{C.FTLARGE_MAX_LR}) comes within {min(abs(x) for x in gaps):.2f}–{max(abs(x) for x in gaps):.2f} "
            f"points of Scratch-B (structured 30/50/70% and unstructured 50/80%) with {ep_ratio}× fewer epochs on "
            f"the pruned model, but it requires an already trained full model ({C.BASE_EPOCHS} epochs).")
    # 6. Global 95% collapse
    un95 = df[(df["type"] == "un") & (df["ratio"] == 95)]
    ul95 = df[(df["type"] == "ul") & (df["ratio"] == 95)]
    mk = masks_95()
    ch = "" if mk is None else ", ".join(str(int(v)) for v in mk[mk["type"] == "un"].sort_values("seed")
                                         ["informative_into_classifier"])
    q = ""
    if dep is not None:
        d = dep.merge(df[["run_id", "type", "ratio"]], on="run_id")
        dr8 = d.groupby("run_id").agg(type=("type", "first"), ratio=("ratio", "first"), drop=("int8_drop", "first"))
        coll = dr8[(dr8["type"] == "un") & (dr8["ratio"] == 95)]["drop"]
        ok = dr8[~((dr8["type"] == "un") & (dr8["ratio"] == 95))]["drop"].abs()
        q = (f" INT8 quantization amplifies the collapse: those models lose up to {coll.max():.2f} points, against "
             f"at most {ok.max():.2f} for every other model.")
    out.append(
        "6. Global 95% magnitude pruning collapses layers. This is a failure mode, not a method comparison. "
        f"{int((un95['acc_fp32'] < COLLAPSE_ACC).sum())} of {len(un95)} global-95% runs end below "
        f"{COLLAPSE_ACC:.0f}% (masks leave {ch} informative channels into the classifier for seeds 0/1/2), against "
        f"{int((ul95['acc_fp32'] < COLLAPSE_ACC).sum())} of {len(ul95)} layer-wise 95% runs." + q)
    # 7. Deployment
    if dep is not None:
        lv = deploy_levels(df, dep)
        b8, b32 = lv.loc[("base", 0), "lat8"], lv.loc[("base", 0), "lat32"]
        st = [lv.loc[("st", r)] for r in ratios]
        un = [lv.loc[("un", r)] for r in (50, 80, 95)]
        out.append(
            "7. Only structured pruning gives real CPU speed-ups. Unstructured pruning reduces the compressed (gzip) "
            "size but not the raw size or the latency. "
            f"{cpu_setup(dep)}: baseline FP32 {b32:.1f} ms, INT8 {b8:.1f} ms. Structured INT8 speed-up vs. the INT8 "
            "baseline: " + " / ".join(f"{b8 / x.lat8:.2f}×" for x in st) + " at 30 / 50 / 70%; structured 70% + INT8 "
            f"vs. the FP32 baseline: {b32 / st[2].lat8:.1f}×. Unstructured 50 / 80 / 95%: "
            + " / ".join(f"{b8 / x.lat8:.2f}×" for x in un) + f", raw INT8 size {un[0].raw8 / 1e6:.1f} MB like the "
            f"baseline, gzip size " + " / ".join(f"{x.gz8 / 1e6:.1f}" for x in un)
            + f" MB vs. {lv.loc[('base', 0), 'gz8'] / 1e6:.1f} MB. The INT8-over-FP32 gain is CPU-dependent "
            f"({b32 / b8:.1f}× here; see \"Dependence on the Kaggle CPU\" below).")
    out += ["", f"{STATS_NOTE} FT-rewind-160 and layer-wise Scratch-B are post-hoc follow-ups (not pre-registered); "
                "layer-wise pruning is an extension.", ""]
    return out


def st70_section(df: pd.DataFrame) -> list[str]:
    """Why FT-large beats Scratch-E at structured 70%: the schedule-matched comparison and the training curves."""
    d_rw = pdiff(df, "ftrw160", "scrE", "st", 70)
    d_rl = pdiff(df, "ftrw160", "ftlarge", "st", 70)
    d_le = pdiff(df, "ftlarge", "scrE", "st", 70)
    if d_rw is None or d_rl is None or d_le is None:
        return []
    final_lr = C.FTLARGE_MAX_LR / C.FTLARGE_DIV_FACTOR / C.FTLARGE_FINAL_DIV_FACTOR
    out = ["## Structured 70%: schedule, not starting weights", "",
           f"FT-large is not a low-LR schedule: it is {C.FT_EPOCHS} epochs of one-cycle, warming up from "
           f"{C.FTLARGE_MAX_LR / C.FTLARGE_DIV_FACTOR:g} to a peak LR of {C.FTLARGE_MAX_LR} over the first "
           f"{C.FTLARGE_PCT_START:.0%} of the steps, then cosine decay to {re.sub(r"e-0*(\d+)", r"e-\1", f"{final_lr:.0e}")}. The low-LR condition is FT-small "
           f"(constant {C.FTSMALL_LR}). The schedule-matched comparison, FT-rewind-160 vs. Scratch-E (identical "
           f"160-epoch step schedule, LR {C.SCRATCH_LR} ×0.1 at epochs 80 and 120), shows that inherited weights give "
           f"no benefit at 70%: {sg(d_rw.mean())} (per seed {seeds_txt(d_rw)}; {consistency(d_rw)}). FT-rewind-160 "
           f"also loses to FT-large ({sg(d_rl.mean())}; per seed {seeds_txt(d_rl)}). FT-large's "
           f"{sg(d_le.mean())} over Scratch-E (per seed {seeds_txt(d_le)}) therefore comes from its schedule "
           "(shorter high-LR exposure and/or cosine one-cycle vs. step decay), not from the starting weights; the "
           "experiment does not separate those two schedule factors.", ""]
    h = histories()
    rows = {}
    for cond in ("ftrw160", "scrE", "ftlarge"):
        fin = []
        for s in range(3):
            g = h[h["run_id"] == f"c10_vgg16_s{s}_st70_{cond}"].sort_values("epoch")
            if len(g):
                fin.append(g.iloc[-1])
        if len(fin) == 3:
            f = pd.DataFrame(fin)
            f["gap"] = f["train_acc"] - f["test_acc"]
            rows[cond] = f
    if set(rows) == {"ftrw160", "scrE", "ftlarge"}:
        def rng(cond, col, nd=2):
            x = rows[cond][col]
            return f"{x.min():.{nd}f}–{x.max():.{nd}f}"
        rw, se = rows["ftrw160"], rows["scrE"]
        under = (rw["train_loss"].values > se["train_loss"].values).all() and \
            (rw["train_acc"].values < se["train_acc"].values).all()
        verdict = ("FT-rewind-160 slightly underfits relative to Scratch-E rather than overfitting: on every seed it "
                   "ends with a higher training loss and a lower training accuracy, and its train−test gap is not "
                   "larger" if under and rw["gap"].max() <= se["gap"].max() + 0.2 else
                   "The curves do not show a clean underfitting or overfitting pattern")
        out += ["Training curves at structured 70% (`raw/histories.csv`; final epoch, range over the 3 seeds; "
                "training loss and accuracy are running averages over the last epoch on augmented data in train mode, "
                "so they are not directly comparable with test accuracy). "
                f"FT-rewind-160: train loss {rng('ftrw160', 'train_loss', 3)}, train acc {rng('ftrw160', 'train_acc')}%, "
                f"test acc {rng('ftrw160', 'test_acc')}%, train−test gap {rng('ftrw160', 'gap')} points. "
                f"Scratch-E: {rng('scrE', 'train_loss', 3)}, {rng('scrE', 'train_acc')}%, {rng('scrE', 'test_acc')}%, "
                f"gap {rng('scrE', 'gap')}. FT-large: {rng('ftlarge', 'train_loss', 3)}, {rng('ftlarge', 'train_acc')}%, "
                f"{rng('ftlarge', 'test_acc')}%, gap {rng('ftlarge', 'gap')}. {verdict}. FT-large fits the training "
                "data least (highest loss) yet tests best, with the smallest gap, consistent with its advantage coming "
                "from the schedule's regularizing effect rather than from a better fit.", ""]
    return out


def latency_pass_agreement(dep: pd.DataFrame) -> str:
    """Pass 1 vs. pass 2 median latency per model: |p1 − p2| / mean, in %."""
    passes = sorted(dep["pass"].unique())
    if len(passes) < 2:
        return ""
    parts = []
    for col, name in (("lat_int8_med", "INT8"), ("lat_fp32_med", "FP32")):
        piv = dep.pivot_table(index="run_id", columns="pass", values=col)
        a, b = piv[passes[0]], piv[passes[1]]
        pct = ((a - b).abs() / ((a + b) / 2) * 100).dropna()
        worst = pct.idxmax()
        parts.append(f"{name} median {pct.median():.2f}%, max {pct.max():.2f}% ({worst})")
    return (f"Latency repeatability, pass 1 vs. pass 2 of the same session ({dep['job'].iloc[0]}, "
            f"{dep['run_id'].nunique()} models, per-model |difference| / mean): " + "; ".join(parts) + ".")


def findings(df: pd.DataFrame, dep: pd.DataFrame | None) -> list[str]:
    base = baseline_stats(df)
    out = ["# Summary of results", "",
           f"Generated by `scripts/make_results_index.py` from `results/raw/`. Accuracies are final-epoch CIFAR-10 test accuracies of VGG-16 (BN), {TRAIN_HW}; "
           f"[min–max over seeds]. Tables report {PM_DEF}. FT-rewind-160 and layer-wise Scratch-B are post-hoc "
           f"follow-ups (not pre-registered).", ""]
    out += main_conclusions(df, dep)
    out += [f"Baseline: {base['mean']:.2f}% [{base['min']:.2f}–{base['max']:.2f}, n={base['n']}] "
            f"(prior work ≈{PRIOR_BASELINE}%).", "",
            "The per-ratio lists below use the secondary rule only (seed-range overlap); the primary "
            "paired sign rule is applied in \"Paired per-seed differences\".", ""]
    for kind in ("st", "un"):
        sub = df[df["type"] == kind]
        if sub.empty:
            continue
        out += [f"## {TYPE_WORD[kind].capitalize()} pruning", ""]
        if kind == "un":
            out += [MAC_CAVEAT, ""]
        for ratio in sorted(sub["ratio"].unique()):
            cells = {c: cell(df, kind, ratio, c) for c in COND_ORDER}
            cells = {c: v for c, v in cells.items() if v}
            ranked = sorted(cells, key=lambda c: -cells[c]["mean"])
            out.append(f"{ratio}% {UNIT[kind].split('% ', 1)[1]}, ranked by "
                       f"mean: " + " > ".join(f"{COND_LABEL[c]} {fmt(cells[c])}" for c in ranked))
            low = sub[(sub["ratio"] == ratio) & (sub["acc_fp32"] < COLLAPSE_ACC)]
            if len(low):
                seeds = sorted(sub[sub["ratio"] == ratio]["seed"].unique())
                per_seed = "; ".join(
                    f"seed {sd}: " + ", ".join(f"{COND_LABEL[r.condition]} {r.acc_fp32:.2f}"
                                               for r in sub[(sub["ratio"] == ratio) & (sub["seed"] == sd)]
                                               .itertuples()) for sd in seeds)
                out.append(f"- Seed-dependent failure: {len(low)} of {len(sub[sub['ratio'] == ratio])} runs end "
                           f"below {COLLAPSE_ACC:.0f}% ({per_seed}). Pairwise comparisons are not meaningful here. "
                           "Likely cause: global magnitude pruning leaves only a handful of live channels in the last "
                           "conv layers (near layer collapse; `raw/masks_95.csv`), "
                           "so the seed's mask largely decides the outcome.")
            else:
                for a, b in PAIRS:
                    if a in cells and b in cells:
                        out.append(f"- {compare(a, cells[a], b, cells[b])}")
            out.append("")
    out += paired_section(df)
    out += st70_section(df)
    out += layerwise_section(df)
    # training speed vs MACs (RQ3, GPU side)
    sp = df.groupby(["type", "ratio"]).agg(s_ep=("s_per_epoch", "mean"), macs=("macs_dense", "mean")).reset_index()
    full = sp[sp["type"] == "base"]
    if len(full):
        f_s, f_m = float(full["s_ep"].iloc[0]), float(full["macs"].iloc[0])
        parts = [f"full model {f_s:.2f} s/epoch"]
        for r in sp[sp["type"] == "st"].itertuples():
            parts.append(f"{r.ratio}% filters removed {r.s_ep:.2f} s ({(1 - r.s_ep / f_s) * 100:.0f}% faster for "
                         f"{(1 - r.macs / f_m) * 100:.0f}% fewer MACs)")
        out += ["## Training speed on GPU (RQ3)", "",
                "Seconds per training epoch incl. evaluation (Colab NVIDIA L4, fp16 autocast, channels_last): "
                + "; ".join(parts) + ". GPU speed is far from proportional to MACs; 70% is slower than 50%, "
                "consistent with channel counts that are not multiples of 8 at 30%/70% (tensor-core alignment).", ""]
    if dep is not None:
        d = dep.merge(df[["run_id", "type", "ratio", "condition"]], on="run_id", how="left")
        per = d.groupby("run_id").agg(type=("type", "first"), ratio=("ratio", "first"),
                                      drop=("int8_drop", "first"), lat8=("lat_int8_med", "mean"),
                                      lat32=("lat_fp32_med", "mean"), gz8=("size_int8_gz", "first"),
                                      raw8=("size_int8", "first")).reset_index()
        b8 = per[per["type"] == "base"]["lat8"].mean()
        b32 = per[per["type"] == "base"]["lat32"].mean()
        # Collapsed = the run's 95% mask leaves < COLLAPSE_CH informative channels into the classifier
        # (`raw/masks_95.csv`; one mask per seed and type, shared by all conditions). FP32 accuracy is not a
        # usable criterion: s2 un95 Scratch-B reaches 84.6% through a single channel.
        mk = masks_95()
        coll = [] if mk is None else [r for r in mk.itertuples() if r.informative_into_classifier < COLLAPSE_CH]
        coll_cells = {f"c10_vgg16_s{int(r.seed)}_{r.cell.split('_', 1)[1]}_" for r in coll}
        ch_max = max((int(r.informative_into_classifier) for r in coll), default=0)
        per["collapsed"] = per["run_id"].map(lambda rid: any(rid.startswith(p) for p in coll_cells))
        ok, bad = per[~per["collapsed"]], per[per["collapsed"]]
        big = per[per["drop"].abs() > 1]
        out += ["## Deployment on CPU (RQ3)", "",
                f"INT8 PTQ (expected to stay within ~1 point of FP32): the {len(ok)} of {len(per)} models without layer "
                f"collapse change by at most {ok['drop'].abs().max():.2f} points (mean {ok['drop'].mean():+.2f}). "
                f"The {len(bad)} collapsed global-95% models (≤ {ch_max} "
                f"informative channels into the classifier) drop {bad['drop'].min():.2f}–{bad['drop'].max():.2f} points"
                + (f"; {len(big)} of them lose more than 1 point: "
                   + ", ".join(f"{r} {v:.2f}" for r, v in zip(big["run_id"], big["drop"]))
                   + ". With so few channels, activation quantization removes most of the signal "
                   "(s2 un95 Scratch-B: 84.59% FP32 through one channel, 42.65% INT8). "
                   if len(big) and big["collapsed"].all() else
                   (f". {len(big)} model(s) lose more than 1 point. " if len(big) else ". "))
                + f"{cpu_setup(dep)}. Baseline latency: FP32 {b32:.2f} ms, INT8 {b8:.2f} ms (INT8 over FP32 "
                f"{b32 / b8:.2f}×, a CPU-dependent number; see below).", "", latency_pass_agreement(dep), ""]
        for kind in ("st", "un", "ul"):
            g = per[per["type"] == kind].groupby("ratio").agg(lat8=("lat8", "mean"), gz8=("gz8", "mean"),
                                                             raw8=("raw8", "mean"))
            if len(g):
                out.append(f"- {TYPE_WORD[kind].capitalize()}: " + "; ".join(
                    f"{int(r)}%: INT8 {row.lat8:.2f} ms ({b8 / row.lat8:.2f}× vs. baseline), size {row.raw8 / 1e6:.1f}"
                    f" MB raw / {row.gz8 / 1e6:.2f} MB gzip" for r, row in g.iterrows()))
        s70 = per[(per["type"] == "st") & (per["ratio"] == 70)]["lat8"].mean()
        out += ["", f"Structured 70% + INT8 vs. the FP32 baseline: {b32:.2f} / {s70:.2f} ms = {b32 / s70:.1f}× "
                f"({b32 / b8:.2f}× from INT8 times {b8 / s70:.2f}× from pruning).", ""]
        out += cross_sweep_section()
    return out


def cross_sweep_section() -> list[str]:
    """Chosen deploy sweep vs. every earlier complete sweep (raw/deploy_crosscheck.csv): CPU dependence."""
    path = RESULTS / "raw" / "deploy_crosscheck.csv"
    if not path.is_file():
        return []
    x = pd.read_csv(path)
    out = ["### Dependence on the Kaggle CPU", "", "Data: `raw/deploy_crosscheck.csv`. Kaggle assigns the CPU per session; each "
           "sweep times all its models in one session, so comparisons inside a sweep are on one CPU. The primary "
           "numbers above come from the latest sweep; earlier sweeps on another CPU, models in common:", ""]
    for job, g in x.groupby("job_other"):
        main_job, cpu_main, cpu_o = g["job_main"].iloc[0], cpu_name(g["cpu_main"].iloc[0]), cpu_name(g["cpu_other"].iloc[0])
        dacc = (g["acc_int8_main"] - g["acc_int8_other"]).abs().max()
        dsize = (g["size_int8_main"] - g["size_int8_other"]).abs().max()
        r8 = g["lat_int8_med_main"] / g["lat_int8_med_other"]
        r32 = g["lat_fp32_med_main"] / g["lat_fp32_med_other"]
        base = g[g["run_id"].str.endswith("_base")]
        sp_m = (base["lat_fp32_med_main"] / base["lat_int8_med_main"]).mean()
        sp_o = (base["lat_fp32_med_other"] / base["lat_int8_med_other"]).mean()
        st = g[g["run_id"].str.contains(r"_st\d+_")].copy()
        st["ratio"] = st["run_id"].str.extract(r"_st(\d+)_")[0].astype(int)
        b8m, b8o = base["lat_int8_med_main"].mean(), base["lat_int8_med_other"].mean()
        lev = st.groupby("ratio")[["lat_int8_med_main", "lat_int8_med_other"]].mean()
        lev_txt = ", ".join(f"{int(r)}% {b8m / v.lat_int8_med_main:.2f}× vs. {b8o / v.lat_int8_med_other:.2f}×"
                            for r, v in lev.iterrows())
        out.append(
            f"- {main_job} ({cpu_main}) vs. {job} ({cpu_o}), {len(g)} models: INT8 accuracy differs by at most "
            f"{dacc:.2f} points and INT8 size by at most {dsize:.0f} bytes. Latency ratio {main_job}/{job}: INT8 "
            f"median {r8.median():.2f} (range {r8.min():.2f}–{r8.max():.2f}), FP32 median {r32.median():.2f} "
            f"(range {r32.min():.2f}–{r32.max():.2f}). INT8-over-FP32 speed-up of the baseline: {sp_m:.2f}× vs. "
            f"{sp_o:.2f}×. Structured INT8 speed-up vs. baseline: {lev_txt}.")
    un = x[x["run_id"].str.contains(r"_u[nl]\d+_")]
    un_sp = ""
    if len(un):
        bm = x[x["run_id"].str.endswith("_base")]
        sm = bm["lat_int8_med_main"].mean() / un["lat_int8_med_main"].mean()
        so = bm["lat_int8_med_other"].mean() / un["lat_int8_med_other"].mean()
        un_sp = f" (unstructured INT8 speed-up {sm:.2f}× vs. {so:.2f}×)"
    out += ["", "So absolute latencies and the INT8-over-FP32 gain depend on the CPU; the speed-up of structured "
                "pruning relative to the unpruned model is nearly identical on both CPUs, and unstructured sparsity "
                f"gives no speed-up on either{un_sp}.", ""]
    return out


def _f3_caption(df: pd.DataFrame, dep) -> str:
    """F3 caption with the global-95% per-seed gaps (not plotted: layer collapse) and the panel scales."""
    un = df[(df["type"] == "un") & (df["ratio"] == 95)]
    piv = un.pivot_table(index="seed", columns="condition", values="acc_fp32")
    per = []
    for cond in ("ftsmall", "ftlarge"):
        if cond in piv.columns and "scrB" in piv.columns:
            g = (piv[cond] - piv["scrB"]).dropna()
            per.append(f"{COND_LABEL[cond]} − Scratch-B " + ", ".join(f"s{int(s)} {sg1(v)}" for s, v in g.items()))
    stp = df[df["type"] == "st"].pivot_table(index=["ratio", "seed"], columns="condition", values="acc_fp32")
    st_lo = min((stp[c] - stp["scrB"]).min() for c in ("ftsmall", "ftlarge", "ftrw160") if c in stp.columns)
    lw_small = pdiff(df, "ftsmall", "scrB", "ul", 95)
    right = [pdiff(df, c, "scrB", "un", r) for c in ("ftsmall", "ftlarge") for r in (50, 80)]
    right += [pdiff(df, c, "scrB", "ul", 95) for c in ("ftlarge", "ftrw160")]
    right = pd.concat([x for x in right if x is not None])
    omit = (f" Layer-wise 95% FT-small − Scratch-B ({sg(lw_small.mean())} points) is omitted to keep the focus on "
            "large-LR recovery." if lw_small is not None else "")
    return (f"Accuracy gap between fine-tuning and Scratch-B, paired by seed, {TRAIN_HW}: markers = mean over 3 "
            "seeds, bars = range of the per-seed gaps (mean ± half-range over 3 seeds). Above zero, fine-tuning is "
            "better; below zero, training from scratch is better. Left: structured pruning (FT-small, FT-large, "
            "FT-rewind-160). Right: unstructured global magnitude pruning at 50% and 80%, plus layer-wise 95% "
            "(hollow markers; extension, FT-large and FT-rewind-160) to the right of the dotted divider."
            + omit + " The two panels use different y-axis scales (structured gaps reach "
            f"{sg1(st_lo)} points; per-seed gaps in the right panel span {sg1(right.min())} to {sg1(right.max())} "
            "points). Global 95% is not "
            "plotted because of layer collapse (seeds disagree by tens of points); its per-seed gaps are "
            + "; ".join(per) + ". FT-rewind-160 and layer-wise 95% are post-hoc follow-ups.")


def _f4_caption(df: pd.DataFrame, dep) -> str:
    if dep is None:
        return "pending (needs the CPU deployment sweep)"
    lv = deploy_levels(df, dep)
    b8, b32 = lv.loc[("base", 0), "lat8"], lv.loc[("base", 0), "lat32"]
    st = " / ".join(f"{b8 / lv.loc[('st', r), 'lat8']:.2f}×" for r in (30, 50, 70))
    return ("Deployment on CPU after INT8 post-training quantization: INT8 test accuracy against INT8 latency "
            "(left), raw INT8 model size (middle) and gzip-compressed INT8 size (right). Markers = mean over 3 "
            "seeds, bars = range over seeds (mean ± half-range over 3 seeds) in both directions; colour = pruning "
            "type (green structured, magenta global unstructured 50/80%, amber layer-wise 95%), marker = condition "
            "(filled = inherited weights). Conditions are shifted sideways by a few points where they would overlap "
            "(the shift is not data). Dashed lines = unpruned baseline: INT8 latency "
            f"{b8:.1f} ms; its FP32 latency, {b32:.1f} ms, is off-chart. Structured INT8 speed-ups vs. the INT8 "
            f"baseline: {st} at 30 / 50 / 70%. Unstructured models run at the baseline's speed. The INT8-over-FP32 "
            f"speed-up ({b32 / b8:.1f}× here) is CPU-dependent: it was 4.5× on an AMD EPYC 7B12 in an earlier sweep, "
            "while the structured speed-ups stayed within 0.1× (`raw/deploy_crosscheck.csv`). Global 95% "
            "unstructured models are excluded: they suffer layer collapse, and INT8 quantization amplifies it "
            f"(Table T3). Layer-wise 95% (extension) is included. Models {TRAIN_HW}; {cpu_setup(dep)}.")


def _f1_caption(df: pd.DataFrame, dep) -> str:
    return (f"Accuracy after structured pruning and recovery, {TRAIN_HW}. Markers = mean over 3 seeds, error bars = "
            "range over seeds (mean ± half-range over 3 seeds); conditions are shifted sideways around each ratio "
            "for legibility. Orange/brown = inherited weights: FT-small (dashed, circle), FT-large (solid, square), "
            "FT-rewind-160 (dark brown, dash-dot, plus; post-hoc). Blue = from scratch: Scratch-E (dashed, "
            "triangle), Scratch-B (solid, diamond). Dashed grey = baseline.")


def _f6_caption(df: pd.DataFrame, dep) -> str:
    s0 = df[(df["type"] == "st") & (df["ratio"] == 50) & (df["seed"] == 0)].set_index("condition")["acc_fp32"]
    rw, sb = cell(df, "st", 50, "ftrw160"), cell(df, "st", 50, "scrB")
    sp = df.groupby(["type", "ratio"])["s_per_epoch"].mean()
    full = float(df[df["type"] == "base"]["macs_dense"].iloc[0])
    rel = float(df[(df["type"] == "st") & (df["ratio"] == 50)]["macs_dense"].iloc[0]) / full
    wall = sp[("st", 50)] / sp[("base", 0)]
    s0_txt = (f"; in seed 0 FT-rewind-160 ends at {s0['ftrw160']:.2f}% vs. Scratch-B {s0['scrB']:.2f}%, unlike the "
              f"3-seed means in T1 ({rw['mean']:.2f}% vs. {sb['mean']:.2f}%)" if rw and "ftrw160" in s0 else "")
    return (f"Recovery curves at 50% structured pruning, seed 0 only{s0_txt}. {TRAIN_HW[0].upper() + TRAIN_HW[1:]}. "
            f"Test accuracy is evaluated every {C.EVAL_EVERY} epochs (and at the last epoch) and never used for any "
            "decision. Left: test accuracy vs. epoch of recovery training. Right: the same curves against cumulative "
            "MAC-weighted training compute in full-model epoch equivalents (epochs × MACs of the pruned model / "
            f"MACs of the full model; 1 epoch at 50% = {rel:.2f}); inherited-weight curves start at 160 because they "
            "depend on the 160-epoch baseline training. This axis is theoretical: measured L4 wall time per epoch "
            f"at 50% was {wall:.2f}× a full-model epoch (mean over all 50% and baseline runs), not {rel:.2f}×. Line "
            "styles and markers as in F1.")


def _f7_caption(df: pd.DataFrame, dep) -> str:
    un = df[(df["type"] == "un") & (df["ratio"] == 95)]
    piv = un.pivot_table(index="seed", columns="condition", values="acc_fp32")
    mk = masks_95()
    near_empty, ch_txt = "", ""
    if mk is not None:
        g = mk[mk["type"] == "un"].sort_values("seed")
        kept = [list(map(int, str(k).split())) for k in g["kept_weights_per_conv"]]
        c12 = [k[11] for k in kept if len(k) > 11]
        c11 = [k[10] for k in kept if len(k) > 10]
        if c12 and c11:
            near_empty = (f" Global magnitude pruning at 95% leaves the last conv layers nearly empty (conv11 keeps "
                          f"{min(c11)}–{max(c11)} and conv12 {min(c12)}–{max(c12)} of their 2.36 M weights): "
                          "layer collapse.")
        ch = dict(zip(g["seed"].astype(int), g["informative_into_classifier"].astype(int)))
        lo, hi = min(ch, key=ch.get), None
        # does fewer channels mean lower accuracy? check every condition for the two lowest-channel seeds
        order = sorted(ch, key=ch.get)
        if len(order) >= 2 and set(order[:2]) <= set(piv.index):
            a, b = order[0], order[1]   # fewest channels, second fewest
            better = all(piv.at[a, c] > piv.at[b, c] for c in piv.columns)
            ch_txt = (" Labels give the channels that still reach the classifier under each global mask (masks are "
                      "shared by all conditions of a seed); they are a symptom of the collapse, not a predictor of "
                      "accuracy" + (f": seed {a} ({ch[a]} channel{'s' if ch[a] != 1 else ''}) beats seed {b} "
                                    f"({ch[b]} channels) in every condition." if better else "."))
    return (f"95% unstructured sparsity, {TRAIN_HW}: global magnitude pruning (protocol, magenta circles) vs. "
            "layer-wise magnitude pruning (extension, not pre-registered, amber squares; Scratch-B post-hoc). One "
            "point per seed; grey lines join the same seed." + near_empty + ch_txt
            + " Dotted line = chance (10%); dashed = baseline.")


ITEMS = [
    ("tables/T1_structured", "table", "Accuracy, parameters, MACs and Scratch-B budget for every structured ratio × "
     "condition.", "RQ1, RQ2",
     lambda df, dep: f"Structured filter pruning of VGG-16 on CIFAR-10, {TRAIN_HW}: final test accuracy ({PM}) of "
     "fine-tuning (FT-small, FT-large; FT-rewind-160 post-hoc) vs. training the pruned architecture from scratch "
     "(Scratch-E, Scratch-B), with the uncapped Scratch-B epochs and the share of a matched compute budget the 320-"
     "epoch cap allows."),
    ("tables/T2_unstructured", "table", "Accuracy, non-zero parameters and effective MACs for every unstructured "
     "sparsity × condition, with per-seed values.", "RQ1, RQ2, RQ3",
     lambda df, dep: f"Unstructured global magnitude pruning, {TRAIN_HW}: final test accuracy ({PM}); global 95% "
     "rows (marked †, layer collapse) show per-seed values instead. Scratch-B epochs come from each seed's effective "
     "MACs (hence 283/284 at 80%). Effective MACs are a theoretical cost: dense hardware runs sparse models at full "
     "cost."),
    ("tables/T3_deployment", "table", "CPU deployment: FP32/INT8 accuracy, size (raw and gzip) and batch-1 "
     "latency per pruning type, ratio and condition, including layer-wise 95%.", "RQ3",
     lambda df, dep: f"Deployment cost on CPU after INT8 post-training quantization ({PM}; global 95% rows per seed, "
     f"layer collapse). Accuracy is re-evaluated on the CPU (see the footnote for GPU vs. CPU accuracy and torch "
     f"versions). {cpu_setup(dep)}. Only structured pruning reduces latency on dense hardware."),
    ("tables/T4_baselines", "table", "Baseline accuracy per seed vs. prior work.", "sanity",
     lambda df, dep: f"Unpruned VGG-16 (BN) baselines, {TRAIN_HW}; summary row {PM}."),
    ("tables/T5_compute", "table", "Jobs, hardware and GPU hours (appendix).", "reproducibility",
     lambda df, dep: "Compute used for all experiments: GPU training on Colab NVIDIA L4; CPU deployment jobs "
     "(C01–C03) on Kaggle train nothing (—)."),
    ("tables/T6_layerwise_vs_global_95", "table", "Extension: 95% unstructured, global vs. layer-wise magnitude "
     "pruning per seed and condition, with the number of channels that still reach the classifier.",
     "RQ3 (extension; explains the 95% collapse)",
     lambda df, dep: f"Layer-wise vs. global magnitude pruning at 95% sparsity (extension, not pre-registered; "
     f"layer-wise Scratch-B is a post-hoc follow-up), {TRAIN_HW}. Global rows (†) show layer collapse and are "
     f"listed per seed; the layer-wise all-seeds row is {PM}."),
    ("figures/F1_structured_acc_vs_ratio", "figure", "Test accuracy vs. structured ratio for the five "
     "conditions; error bars = seed range; dashed = baseline.", "RQ1, RQ2", _f1_caption),
    ("figures/F2_unstructured_acc_vs_ratio", "figure", "Not used in the paper (Tables T2/T6 and Figures F3/F7 "
     "cover unstructured pruning); kept for reference. Unstructured accuracy vs. sparsity with a broken y-axis for "
     "the collapsed 95% seeds.", "—",
     lambda df, dep: "Not used in the paper."),
    ("figures/F3_ft_minus_scratch", "figure", "Fine-tuning minus Scratch-B accuracy gap per ratio, paired by seed, "
     "both pruning types, with a separate layer-wise 95% point; zero line = parity.", "RQ2", _f3_caption),
    ("figures/F4_deployment_int8", "figure", "INT8 "
     "accuracy vs. INT8 latency | raw INT8 size | gzip INT8 size, seed means with half-range bars.", "RQ3",
     _f4_caption),
    ("figures/F6_training_curves_st50", "figure", "Test accuracy vs. epoch (left) and vs. cumulative MAC-weighted "
     "training compute (right) for every condition at 50% structured, seed 0.", "RQ1, RQ2", _f6_caption),
    ("figures/F7_layerwise_vs_global_95", "figure", "Extension: accuracy at 95% sparsity, global (magenta circles) "
     "vs. layer-wise (amber squares) magnitude pruning, one point per seed, grey lines join the same seed.",
     "RQ3 (extension)", _f7_caption),
]


def key_numbers(name: str, df: pd.DataFrame, dep) -> str:
    base = baseline_stats(df)

    def c(kind, r, cond):
        x = cell(df, kind, r, cond)
        return f"{x['mean']:.2f}" if x else "–"
    if name.endswith("T1_structured") or name.endswith("F1_structured_acc_vs_ratio"):
        s = (f"Scratch-B {c('st', 30, 'scrB')} / {c('st', 50, 'scrB')} / {c('st', 70, 'scrB')} vs. FT-large "
             f"{c('st', 30, 'ftlarge')} / {c('st', 50, 'ftlarge')} / {c('st', 70, 'ftlarge')} vs. FT-small "
             f"{c('st', 30, 'ftsmall')} / {c('st', 50, 'ftsmall')} / {c('st', 70, 'ftsmall')}")
        if cell(df, "st", 50, "ftrw160"):
            s += (f" vs. FT-rewind-160 {c('st', 30, 'ftrw160')} / {c('st', 50, 'ftrw160')} / "
                  f"{c('st', 70, 'ftrw160')}")
        return s + " (30/50/70%, means over 3 seeds)"
    if name.endswith("T2_unstructured") or name.endswith("F2_unstructured_acc_vs_ratio"):
        low = df[(df["type"] == "un") & (df["acc_fp32"] < COLLAPSE_ACC)]
        return (f"FT-large {c('un', 50, 'ftlarge')} / {c('un', 80, 'ftlarge')} at 50/80%; "
                f"{len(low)} of {len(df[(df['type'] == 'un') & (df['ratio'] == 95)])} global-95% runs below "
                f"{COLLAPSE_ACC:.0f}%")
    if name.endswith("T4_baselines"):
        return f"{base['mean']:.2f} ± {(base['max'] - base['min']) / 2:.2f}% (n={base['n']}) vs. ≈{PRIOR_BASELINE}%"
    if name.endswith("T5_compute"):
        jb = jobs()
        jb = jb[~jb["smoke"] & (jb["platform"] != "kaggle-cpu")]
        return f"{int(jb['runs_done'].sum())} runs, {jb['gpu_h_runs'].sum():.1f} GPU-h of training"
    if name.endswith("F3_ft_minus_scratch"):
        def gap(kind, r, cond):
            a, b = cell(df, kind, r, cond), cell(df, kind, r, "scrB")
            return f"{a['mean'] - b['mean']:+.2f}" if a and b else "–"
        s = (f"structured FT-large − Scratch-B {gap('st', 30, 'ftlarge')} / {gap('st', 50, 'ftlarge')} / "
             f"{gap('st', 70, 'ftlarge')}; FT-small − Scratch-B {gap('st', 30, 'ftsmall')} / "
             f"{gap('st', 50, 'ftsmall')} / {gap('st', 70, 'ftsmall')}")
        if cell(df, "st", 50, "ftrw160"):
            s += (f"; FT-rewind-160 − Scratch-B {gap('st', 30, 'ftrw160')} / {gap('st', 50, 'ftrw160')} / "
                  f"{gap('st', 70, 'ftrw160')}")
        return s + " (30/50/70%)"
    if name.endswith("F6_training_curves_st50"):
        return ", ".join(f"{COND_LABEL[k]} {c('st', 50, k)}" for k in COND_ORDER if cell(df, "st", 50, k)) \
            + " (final, means over 3 seeds)"
    if name.endswith("T6_layerwise_vs_global_95") or name.endswith("F7_layerwise_vs_global_95"):
        if df[df["type"] == "ul"].empty:
            return "pending"
        return "; ".join(f"{COND_LABEL[k]} global {c('un', 95, k)} vs. layer-wise {c('ul', 95, k)}"
                         for k in COND_ORDER if k != "ftrw160" and cell(df, "ul", 95, k)) + " (means over 3 seeds)"
    if dep is not None and (name.endswith("T3_deployment") or name.endswith("F4_deployment_int8")):
        d = dep.merge(df[["run_id", "type", "ratio"]], on="run_id")
        b8 = d[d["type"] == "base"]["lat_int8_med"].mean()
        s70 = d[(d["type"] == "st") & (d["ratio"] == 70)]["lat_int8_med"].mean()
        u95 = d[(d["type"] == "ul") & (d["ratio"] == 95)]["lat_int8_med"].mean()
        return f"INT8 latency baseline {b8:.2f} ms, st70 {s70:.2f} ms, layer-wise 95% {u95:.2f} ms"
    return "pending (needs the CPU deployment sweep)" if dep is None else ""


def main() -> None:
    df = runs()
    dep = deploy()
    summary = findings(df, dep)
    (RESULTS / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    lines = ["# Results", "", "Generated by `scripts/make_results_index.py`; do not edit by hand.", "",
             "Regenerate everything from `artifacts/` with:", "",
             "```", "python scripts/aggregate.py && python scripts/make_tables.py && python scripts/make_figures.py "
             "&& python scripts/make_results_index.py", "```", "",
             "Findings with numbers: [summary.md](summary.md). Raw data: `raw/runs.csv` (one row per run), "
             "`raw/histories.csv` (per-epoch), `raw/deploy.csv` (CPU deployment sweep), `raw/jobs.csv`, "
             "`raw/masks_95.csv` (channels left by the 95% masks), `raw/paired_differences.csv` (per-seed paired "
             "differences between conditions), `raw/timing.json`.", "",
             f"Every ± in tables and figures is the {PM_DEF}. All models were {TRAIN_HW}; "
             f"{cpu_setup(dep)}. FT-rewind-160 and layer-wise Scratch-B are post-hoc follow-ups (not "
             "pre-registered); layer-wise pruning is an extension.", "",
             "Used in the paper: T1–T6, F1, F3, F4, F6, F7. F2 is generated but not used.", "",
             "Research questions: (RQ1) does training from scratch match fine-tuning across pruning levels? "
             "(RQ2) does the answer change with a large fine-tuning LR? (RQ3) do structured and unstructured "
             "pruning differ in conclusions and real speed-ups?", ""]
    for name, kind, desc, rq, cap_fn in ITEMS:
        cap = cap_fn(df, dep)
        exts = ["csv", "md", "tex"] if kind == "table" else ["pdf", "png"]
        base_dir = TABLES if kind == "table" else FIGURES
        stem = name.split("/")[1]
        present = [e for e in exts if (base_dir / f"{stem}.{e}").is_file()]
        files = ", ".join(f"[{e}]({name}.{e})" for e in present) or "missing (needs the CPU sweep)"
        lines += [f"## {stem}", "", f"- Files: {files}", f"- Shows: {desc}", f"- Answers: {rq}",
                  f"- Caption: {cap}", f"- Key numbers: {key_numbers(name, df, dep)}", ""]
    (RESULTS / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"results/README.md ({len(ITEMS)} items), results/summary.md ({len(summary)} lines)")


if __name__ == "__main__":
    main()
