"""Shared loading/aggregation for make_tables.py, make_figures.py, make_results_index.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

PRIOR_BASELINE = 93.5   # prior work reports ≈93.5% for VGG-16 on CIFAR-10
COND_LABEL = {"base": "Baseline", "ftsmall": "FT-small", "ftlarge": "FT-large", "ftrw160": "FT-rewind-160",
              "scrE": "Scratch-E", "scrB": "Scratch-B"}
COND_ORDER = ["ftsmall", "ftlarge", "ftrw160", "scrE", "scrB"]
TYPE_LABEL = {"st": "structured", "un": "unstructured", "ul": "unstructured layer-wise", "base": "baseline"}
COLLAPSE_CH = 64   # informative channels into the classifier below which a 95% mask counts as collapsed

# ± everywhere is the half-range over seeds, (max − min) / 2, never a standard deviation.
N_SEEDS = 3
PM = f"mean ± half-range over {N_SEEDS} seeds"
PM_DEF = f"mean ± half-range, (max − min)/2, over {N_SEEDS} seeds; not a standard deviation"

# Paired per-seed differences (same seed = same baseline, same pruned cell/mask, same data order).
PAIRED = [("ftlarge", "scrB"), ("ftrw160", "scrB"), ("ftrw160", "scrE"), ("ftlarge", "scrE")]
# Decision rules. Primary: paired sign rule ("consistent across all three seeds" = 3/3 same sign). Secondary, more
# conservative: seed-range overlap. Neither is a significance test: with n = 3 a two-sided sign test gives
# p = 2 × 0.5³ = 0.25 even for 3/3 agreement, so p < 0.05 is unreachable.
SIGN_TEST_P = 2 * 0.5 ** N_SEEDS
# |mean paired difference| below this is a practical tie even if the sign is consistent ("about 0.1 points or less";
# 0.01 points = one test image of 10,000).
PRACTICAL_TIE = 0.15


def cpu_name(dep) -> str:
    """'Intel(R) Xeon(R) CPU @ 2.20GHz' -> 'Intel Xeon @ 2.20 GHz' for captions (a deploy frame or a raw name)."""
    import re
    raw = dep if isinstance(dep, str) else str(dep["cpu_model"].iloc[0])
    s = re.sub(r"\((R|TM)\)", "", raw)
    s = re.sub(r"\s+CPU\s+@", " @", s)
    s = re.sub(r"(\d)GHz", r"\1 GHz", s)
    return re.sub(r"\s+", " ", s).strip()


def runs() -> pd.DataFrame:
    return pd.read_csv(RAW / "runs.csv")


def deploy() -> pd.DataFrame | None:
    p = RAW / "deploy.csv"
    return pd.read_csv(p) if p.is_file() else None


def masks_95() -> pd.DataFrame | None:
    p = RAW / "masks_95.csv"
    return pd.read_csv(p) if p.is_file() else None


def paired() -> pd.DataFrame | None:
    p = RAW / "paired_differences.csv"
    return pd.read_csv(p) if p.is_file() else None


def collapsed_cells(masks: pd.DataFrame | None) -> set[tuple[str, int, int]]:
    """(type, ratio, seed) of 95% masks with fewer than COLLAPSE_CH informative channels into the classifier."""
    if masks is None:
        return set()
    return {(r.type, 95, int(r.seed)) for r in masks.itertuples() if r.informative_into_classifier < COLLAPSE_CH}


def is_collapsed_cell(df_or_kind, ratio=None) -> bool:
    """Global 95% unstructured = layer collapse (all 3 seeds' masks: 1–10 channels reach the classifier)."""
    return df_or_kind == "un" and int(ratio or 0) == 95


def paired_differences(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (type, ratio, seed, pair): acc(a) − acc(b) for the PAIRED condition pairs."""
    rows = []
    for (kind, ratio), g in df[df["type"] != "base"].groupby(["type", "ratio"]):
        piv = g.pivot_table(index="seed", columns="condition", values="acc_fp32")
        for a, b in PAIRED:
            if a not in piv.columns or b not in piv.columns:
                continue
            for seed, d in (piv[a] - piv[b]).dropna().items():
                rows.append({"type": kind, "ratio": int(ratio), "seed": int(seed), "a": a, "b": b,
                             "pair": f"{COND_LABEL[a]} − {COND_LABEL[b]}", "acc_a": round(piv.at[seed, a], 2),
                             "acc_b": round(piv.at[seed, b], 2), "diff": round(float(d), 2)})
    return pd.DataFrame(rows, columns=["type", "ratio", "seed", "a", "b", "pair", "acc_a", "acc_b", "diff"])


def sign_summary(diffs: pd.Series) -> dict:
    """Sign consistency of paired differences over seeds: 'positive'/'negative' only if every seed agrees."""
    d = diffs.dropna()
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    n = len(d)
    verdict = "positive" if n and n_pos == n else "negative" if n and n_neg == n else "mixed"
    return {"n": n, "n_pos": n_pos, "n_neg": n_neg, "mean": d.mean() if n else float("nan"),
            "min": d.min() if n else float("nan"), "max": d.max() if n else float("nan"), "verdict": verdict}


def histories() -> pd.DataFrame:
    return pd.read_csv(RAW / "histories.csv")


def jobs() -> pd.DataFrame:
    return pd.read_csv(RAW / "jobs.csv")


def stats(x: pd.Series) -> dict:
    """mean ± half-range over seeds, plus min/max/n."""
    x = x.dropna()
    return {"mean": x.mean(), "half_range": (x.max() - x.min()) / 2 if len(x) else float("nan"),
            "min": x.min(), "max": x.max(), "n": int(len(x))}


def pm(mean: float, half: float, nd: int = 2) -> str:
    if pd.isna(mean):
        return "–"
    return f"{mean:.{nd}f} ± {half:.{nd}f}"


def by_cell(df: pd.DataFrame, kind: str, value: str = "acc_fp32") -> pd.DataFrame:
    """One row per (ratio, condition) of pruning type `kind` with seed stats of `value`."""
    rows = []
    sub = df[df["type"] == kind]
    for (ratio, cond), g in sub.groupby(["ratio", "condition"]):
        s = stats(g[value])
        rows.append({"ratio": int(ratio), "condition": cond, **s, "seeds": ",".join(map(str, sorted(g["seed"])))})
    out = pd.DataFrame(rows)
    if len(out):
        out["corder"] = out["condition"].map({c: i for i, c in enumerate(COND_ORDER)})
        out = out.sort_values(["ratio", "corder"]).drop(columns="corder").reset_index(drop=True)
    return out


def baseline_stats(df: pd.DataFrame) -> dict:
    return stats(df[df["type"] == "base"]["acc_fp32"])


def ranges_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def write_table(df: pd.DataFrame, name: str, caption: str, label: str, col_fmt: str | None = None,
                notes: list[str] | None = None) -> list[str]:
    """Write <name>.csv, .md and .tex (booktabs). `df` is already formatted for display. `notes` are footnotes:
    printed under the table in .md and .tex (the .csv holds data only)."""
    notes = notes or []
    TABLES.mkdir(parents=True, exist_ok=True)
    paths = []
    p = TABLES / f"{name}.csv"
    df.to_csv(p, index=False)
    paths.append(p)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    if notes:
        md += [""] + [f"{n}" + "  " for n in notes]   # two trailing spaces = markdown line break
    p = TABLES / f"{name}.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    paths.append(p)

    def tex(s) -> str:
        s = str(s)
        for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
            s = s.replace(a, b)
        for a, b in (("±", r"$\pm$"), ("–", "--"), ("×", r"$\times$"), ("≈", r"$\approx$"), ("−", r"$-$"),
                     ("Δ", r"$\Delta$"), ("†", r"$^\dagger$"), ("≤", r"$\le$"), ("≥", r"$\ge$")):
            s = s.replace(a, b)
        return s

    col_fmt = col_fmt or ("l" * min(2, len(cols)) + "r" * max(0, len(cols) - 2))
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{tex(caption)}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{col_fmt}}}", r"\toprule", " & ".join(tex(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(tex(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines += [r"\par\smallskip\footnotesize"] + [tex(n) + r"\\" for n in notes]
    lines += [r"\end{table}"]
    p = TABLES / f"{name}.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths.append(p)
    return [str(x) for x in paths]
