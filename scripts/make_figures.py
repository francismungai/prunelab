"""results/raw/ -> results/figures/ (.pdf vector + .png 300 dpi). Shared style in plot_style.py.

Used in the paper: F1, F3, F4 (deployment, 3 panels), F6, F7. F2 is still generated but not
used in the paper (T2, F3 and F7 cover unstructured pruning). Error bars everywhere = seed range, i.e. the plotted mean
± half-range over 3 seeds (never a standard deviation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

import plot_style as S
from _results import FIGURES, baseline_stats, deploy, histories, masks_95, runs

OFFSET = {"ftsmall": -2.0, "ftlarge": -1.0, "ftrw160": 0.0, "scrE": 1.0, "scrB": 2.0}   # x jitter (ratio units)
SPLIT = 5.0      # seed range (points) above which a cell's mean is meaningless: plot seeds individually
F4_SHIFT_PT = {"ftsmall": -3.0, "ftlarge": -1.5, "ftrw160": 0.0, "scrE": 1.5, "scrB": 3.0}   # F4 sideways shift


def _cell_lines(ax_list, df: pd.DataFrame, kind: str, yranges=None) -> tuple[list, bool]:
    """Mean ± seed range joined by lines; cells whose seeds disagree by > SPLIT points (layer collapse) are drawn
    as one hollow marker per seed, not joined. `yranges` (one (lo, hi) per axis, broken y-axis) puts each seed
    marker in exactly one panel. Returns (legend handles, any split cell drawn)."""
    yranges = yranges or [(-np.inf, np.inf)] * len(ax_list)
    handles, split_any = [], False
    sub = df[df["type"] == kind]
    for cond in S.COND_ORDER:
        g = sub[sub["condition"] == cond]
        if g.empty:
            continue
        st = S.COND[cond]
        agg = g.groupby("ratio")["acc_fp32"].agg(["mean", "min", "max", "count"]).reset_index()
        split = (agg["max"] - agg["min"]) > SPLIT
        ok = agg[~split]
        x = ok["ratio"] + OFFSET[cond]
        for ax, (lo, hi) in zip(ax_list, yranges):
            ax.errorbar(x, ok["mean"], yerr=[ok["mean"] - ok["min"], ok["max"] - ok["mean"]],
                        color=st["color"], ls=st["ls"], marker=st["marker"], markersize=S.ms(cond), capsize=2,
                        elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.6, label=st["label"], zorder=3)
            for r in agg[split]["ratio"]:
                y = g[g["ratio"] == r]["acc_fp32"]
                y = y[(y >= lo) & (y < hi)]
                ax.scatter(np.full(len(y), r + OFFSET[cond]), y, marker=st["marker"], s=20, facecolor="white",
                           edgecolor=st["color"], linewidth=1.0, zorder=4)
        split_any |= bool(split.any())
        handles.append(S.cond_handle(cond))
    return handles, split_any


def _baseline(ax_list, base: dict, label: bool = True, where: str = "below-right", y: float | None = None) -> None:
    """Dashed baseline; label placed in a free spot ('below-right' or 'above-left') after ylim is final."""
    y = base["mean"] if y is None else y
    for i, ax in enumerate(ax_list):
        ax.axhline(y, color=S.GRAY, ls=(0, (4, 3)), lw=1.0, zorder=1)
        if label and i == 0:
            dy = 0.04 * np.diff(ax.get_ylim())[0]
            x, yy, va, ha = ((0.99, y - dy, "top", "right") if where == "below-right"
                             else (0.01, y + dy / 4, "bottom", "left"))
            ax.text(x, yy, f"baseline {y:.2f}%", transform=ax.get_yaxis_transform(), va=va, ha=ha,
                    fontsize=6.5, color=S.INK)


def f_acc_vs_ratio(df: pd.DataFrame, kind: str, name: str, xlabel: str) -> list[str]:
    base = baseline_stats(df)
    sub = df[df["type"] == kind]
    lo_all = sub["acc_fp32"].min()
    ratios = sorted(sub["ratio"].unique())
    if lo_all < 80:  # broken y-axis: upper panel for the normal range, lower panel for collapsed seeds
        fig, (ax, ax2) = plt.subplots(2, 1, sharex=True, figsize=(S.SINGLE_COL[0], 3.0),
                                      gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08})
        normal = sub[sub["acc_fp32"] >= 80]["acc_fp32"]
        ax.set_ylim(np.floor(normal.min() - 0.5), np.ceil(max(normal.max(), base["mean"]) + 0.3))
        ax2.set_ylim(0, max(80, np.ceil((sub[sub["acc_fp32"] < 80]["acc_fp32"].max() + 4) / 5) * 5))
        handles, split_any = _cell_lines([ax, ax2], df, kind, yranges=[(80, np.inf), (-np.inf, 80)])
        _baseline([ax], base)
        legend_ax = ax2
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False)
        ax2.spines["top"].set_visible(False)
        d = 0.012
        for a, y in ((ax, 0), (ax2, 1)):
            a.plot((-d, +d), (y - d * 3, y + d * 3), transform=a.transAxes, color="#888888", lw=0.6, clip_on=False)
        ax2.set_xlabel(xlabel)
        fig.text(0.0, 0.5, "Test accuracy (%)", rotation=90, va="center", ha="left")
        axes = [ax, ax2]
    else:
        fig, ax = plt.subplots(figsize=(S.SINGLE_COL[0], 2.7))
        handles, split_any = _cell_lines([ax], df, kind)
        ax.set_ylim(*ax.get_ylim())
        _baseline([ax], base)
        legend_ax = ax
        ax.set_ylabel("Test accuracy (%)")
        ax.set_xlabel(xlabel)
        axes = [ax]
    axes[-1].set_xticks(ratios)
    for a in axes:
        a.set_xlim(min(ratios) - 6, max(ratios) + 4)
    legend_ax.legend(handles=handles, loc="lower left", ncol=2, handlelength=2.6, columnspacing=1.0)
    if split_any:   # free corner of the top panel (the normal-range lines sit near the baseline)
        axes[0].text(0.02, 0.04, "Hollow markers: individual seeds\n(seed range > 5 points, mean not shown)",
                     transform=axes[0].transAxes, ha="left", va="bottom", fontsize=6, color=S.INK)
    return S.save(fig, FIGURES, name)


# ---------------------------------------------------------------- F3: fine-tuning − Scratch-B, paired by seed

def _gap(df: pd.DataFrame, kind: str, ratio: int, cond: str) -> pd.Series:
    g = df[(df["type"] == kind) & (df["ratio"] == ratio)]
    piv = g.pivot_table(index="seed", columns="condition", values="acc_fp32")
    if cond not in piv.columns or "scrB" not in piv.columns:
        return pd.Series(dtype=float)
    return (piv[cond] - piv["scrB"]).dropna()


def _gap_point(ax, x: float, gaps: pd.Series, cond: str, hollow: bool = False):
    st = S.COND[cond]
    m = gaps.mean()
    return ax.errorbar([x], [m], yerr=[[m - gaps.min()], [gaps.max() - m]], color=st["color"], ls="none",
                       marker=st["marker"], capsize=2, elinewidth=0.8, markersize=S.ms(cond) + 0.5,
                       markerfacecolor="white" if hollow else st["color"],
                       markeredgecolor=st["color"] if hollow else "white", markeredgewidth=1.0 if hollow else 0.6,
                       zorder=3)


def _zero_cue(ax) -> None:
    """Zero line plus a 'fine-tuning better ↑ / scratch better ↓' cue just outside the right edge at y = 0, where no
    data point can collide with it."""
    ax.axhline(0, color=S.GRAY, lw=0.8, zorder=1)
    tr = ax.get_yaxis_transform()
    lo, hi = ax.get_ylim()
    pad = 0.015 * (hi - lo)
    kw = dict(transform=tr, ha="left", fontsize=6, color=S.INK, clip_on=False, linespacing=1.0)
    ax.text(1.02, pad, "↑ fine-tuning\n   better", va="bottom", **kw)
    ax.text(1.02, -pad, "↓ scratch\n   better", va="top", **kw)


def f3_gap(df: pd.DataFrame) -> list[str]:
    """FT − Scratch-B per seed (mean, bars = seed range). Left: structured. Right: unstructured global 50/80% plus a
    separate, marked layer-wise 95% point. Global 95% is not plotted (layer collapse; per-seed gaps in the caption).
    Separate y-axes."""
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(S.DOUBLE_PANEL[0], 2.7), sharey=False,
                                   gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.42})
    st_conds = [c for c in ("ftsmall", "ftlarge", "ftrw160") if c in set(df[df["type"] == "st"]["condition"])]
    off = {"ftsmall": -2.2, "ftlarge": 0.0, "ftrw160": 2.2}
    for cond in st_conds:
        st = S.COND[cond]
        pts = [(r, _gap(df, "st", r, cond)) for r in (30, 50, 70)]
        pts = [(r, g) for r, g in pts if len(g)]
        xs = [r + off[cond] for r, _ in pts]
        ms = [g.mean() for _, g in pts]
        axl.plot(xs, ms, color=st["color"], ls=st["ls"], lw=1.2, zorder=2)
        for x, (_, g) in zip(xs, pts):
            _gap_point(axl, x, g, cond)
    axl.set_xticks([30, 50, 70])
    axl.set_xlim(23, 77)
    axl.set_xlabel("Filters removed per layer (%)")
    axl.set_ylabel("Accuracy gap vs. Scratch-B (points)")

    # right panel: categorical x: 50, 80 (global), then layer-wise 95% after a divider
    pos = {50: 0.0, 80: 1.0}
    offr = {"ftsmall": -0.18, "ftlarge": 0.0, "ftrw160": 0.18}
    for cond in ("ftsmall", "ftlarge"):
        st = S.COND[cond]
        pts = [(r, _gap(df, "un", r, cond)) for r in (50, 80)]
        pts = [(r, g) for r, g in pts if len(g)]
        if not pts:
            continue
        xs = [pos[r] + offr[cond] for r, _ in pts]
        axr.plot(xs, [g.mean() for _, g in pts], color=st["color"], ls=st["ls"], lw=1.2, zorder=2)
        for x, (_, g) in zip(xs, pts):
            _gap_point(axr, x, g, cond)
    lw_x = 2.3
    lw_any = False
    for cond in ("ftlarge", "ftrw160"):
        g = _gap(df, "ul", 95, cond)
        if len(g):
            _gap_point(axr, lw_x + offr[cond] * 1.2, g, cond, hollow=True)
            lw_any = True
    axr.axvline(1.65, color="#BBBBBB", lw=0.8, ls=":", zorder=1)
    axr.set_xticks([0, 1, lw_x])
    axr.set_xticklabels(["50", "80", "95\nlayer-wise (ext.)" if lw_any else "95\nlayer-wise (pending)"])
    axr.set_xlim(-0.6, 2.9)
    axr.set_xlabel("Weight sparsity (%)")
    axr.text(0.5, 1.0, "global magnitude", transform=blended_transform_factory(axr.transData, axr.transAxes),
             ha="center", va="bottom", fontsize=6, color="#555555")
    for ax in (axl, axr):
        ax.set_ylim(*ax.get_ylim())
        _zero_cue(ax)
    handles = [S.cond_handle(c, label=f"{S.COND[c]['label']} − Scratch-B") for c in st_conds]
    handles.append(Line2D([], [], color="#777777", ls="none", marker="o", markerfacecolor="white",
                          label="hollow: layer-wise 95% (ext.)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=len(handles), fontsize=6.5,
               handlelength=2.4, columnspacing=1.2)
    return S.save(fig, FIGURES, "F3_ft_minus_scratch")


# ---------------------------------------------------------------- F4: deployment (3 panels)

def _deploy_cells(df: pd.DataFrame, dep: pd.DataFrame) -> pd.DataFrame:
    """Seed means and half-ranges per (type, ratio, condition). Global 95% (layer collapse) is excluded."""
    per = dep.groupby("run_id").agg(acc_int8=("acc_int8", "first"), lat8=("lat_int8_med", "mean"),
                                    size_int8=("size_int8", "first"), size_int8_gz=("size_int8_gz", "first"))
    pts = per.join(df.set_index("run_id")[["type", "ratio", "condition", "seed"]]).reset_index()
    pts = pts[~((pts["type"] == "un") & (pts["ratio"] == 95))]
    rows = []
    for (kind, ratio, cond), g in pts.groupby(["type", "ratio", "condition"]):
        r = {"type": kind, "ratio": ratio, "condition": cond, "n": len(g)}
        for c in ("acc_int8", "lat8", "size_int8", "size_int8_gz"):
            r[c], r[c + "_hr"] = g[c].mean(), (g[c].max() - g[c].min()) / 2
        rows.append(r)
    return pd.DataFrame(rows)


def f4_deploy(df: pd.DataFrame, dep: pd.DataFrame) -> list[str]:
    cells = _deploy_cells(df, dep)
    base = cells[cells["type"] == "base"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE_PANEL[0], 2.6), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    panels = (("lat8", 1.0, "INT8 latency, batch 1 (ms)", False),
              ("size_int8", 1e-6, "INT8 model size (MB)", True),
              ("size_int8_gz", 1e-6, "INT8 size, gzip-compressed (MB)", True))
    pts = cells[cells["type"] != "base"]
    lat_max = float((pts["lat8"] + pts["lat8_hr"]).max())
    for ax, (col, sc, xl, logx) in zip(axes, panels):
        ax.axhline(base["acc_int8"], color=S.GRAY, ls=(0, (4, 3)), lw=0.9, zorder=1)
        ax.axvline(base[col] * sc, color=S.GRAY, ls=(0, (4, 3)), lw=0.9, zorder=1)
        for r in pts.itertuples():
            colr = S.TYPE[r.type]["color"]
            st = S.COND[r.condition]
            filled = r.condition in S.INHERITED
            # conditions share x within a cell (same architecture): shift sideways by a few points, in display
            # units so the shift is the same on linear and log axes (legibility only; the caption says so)
            shift = ScaledTranslation(F4_SHIFT_PT[r.condition] / 72, 0, fig.dpi_scale_trans)
            ax.errorbar(getattr(r, col) * sc, r.acc_int8, xerr=getattr(r, col + "_hr") * sc, yerr=r.acc_int8_hr,
                        ls="none", marker=st["marker"], markersize=S.ms(r.condition), capsize=1.5, elinewidth=0.7,
                        color=colr, markerfacecolor=colr if filled else "white", markeredgecolor=colr,
                        markeredgewidth=0.9, zorder=3, transform=ax.transData + shift)
        ax.scatter(base[col] * sc, base["acc_int8"], marker="*", s=70, color=S.INK, zorder=4, edgecolor="white",
                   linewidth=0.5)
        if logx:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(0.9, 22)
        else:
            ax.set_xlim(0, max(lat_max, base[col] * sc) * 1.12)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("INT8 test accuracy (%)")
    axes[0].text(base["lat8"] - 0.12, 0.02, f"baseline\n{base['lat8']:.1f} ms", ha="right", va="bottom",
                 fontsize=6, color=S.INK, transform=blended_transform_factory(axes[0].transData, axes[0].transAxes))
    lo = np.floor(min(cells["acc_int8"] - cells["acc_int8_hr"]) - 0.4)
    axes[0].set_ylim(lo, np.ceil(max(cells["acc_int8"] + cells["acc_int8_hr"]) + 0.3))
    types = [k for k in ("st", "un", "ul") if k in set(cells["type"])]
    h_type = [Line2D([], [], marker="o", ls="", color=S.TYPE[k]["color"],
                     label=S.TYPE[k]["label"].replace("Unstructured, global (weights)", "Unstructured, global 50/80%")
                     .replace("Unstructured, layer-wise (ext.)", "Layer-wise 95% (ext.)")) for k in types]
    h_type.append(Line2D([], [], marker="*", ls="", color=S.INK, markersize=8, label="Baseline (dashed lines)"))
    conds = [c for c in S.COND_ORDER if c in set(cells["condition"])]
    h_cond = [Line2D([], [], marker=S.COND[c]["marker"], ls="", markersize=S.ms(c),
                     markerfacecolor=("#777777" if c in S.INHERITED else "white"), markeredgecolor="#777777",
                     label=S.COND[c]["label"]) for c in conds]
    l1 = fig.legend(handles=h_type, title="Pruning type", loc="upper left", bbox_to_anchor=(0.06, -0.06), ncol=2,
                    fontsize=6.5, title_fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
    l1._legend_box.align = "left"
    l2 = fig.legend(handles=h_cond, title="Condition (filled = inherited weights)", loc="upper left",
                    bbox_to_anchor=(0.55, -0.06), ncol=3, fontsize=6.5, title_fontsize=6.5, handletextpad=0.3,
                    columnspacing=1.0)
    l2._legend_box.align = "left"
    return S.save(fig, FIGURES, "F4_deployment_int8")


# ---------------------------------------------------------------- F6: training curves at 50% structured

def f6(df: pd.DataFrame, hist: pd.DataFrame) -> list[str]:
    """Left: test acc vs. epoch of recovery training (seed 0, st50). Right: the same curves against cumulative
    MAC-weighted training compute in full-model epoch equivalents; inherited-weight curves start at 160 (the
    baseline training they depend on)."""
    base = baseline_stats(df)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(S.DOUBLE_PANEL[0], 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    full = float(df[df["type"] == "base"]["macs_dense"].iloc[0])
    st50 = df[(df["type"] == "st") & (df["ratio"] == 50)]
    rel = float(st50["macs_dense"].iloc[0]) / full
    handles = []
    for cond in S.COND_ORDER:
        rid = f"c10_vgg16_s0_st50_{cond}"
        h = hist[(hist["run_id"] == rid) & hist["test_acc"].notna()]
        if h.empty:
            continue
        st = S.COND[cond]
        x0 = 160.0 if cond in S.INHERITED else 0.0
        for a, x in ((ax, h["epoch"]), (ax2, x0 + h["epoch"] * rel)):
            a.plot(x, h["test_acc"], color=st["color"], ls=st["ls"], lw=1.2)
            a.scatter(x.iloc[-1], h["test_acc"].iloc[-1], marker=st["marker"], color=st["color"],
                      s=S.ms(cond) ** 2, zorder=3, edgecolor="white", linewidth=0.5)
        handles.append(S.cond_handle(cond))
    ax.set_ylim(70, 95)
    _baseline([ax], base, where="above-left")
    _baseline([ax2], base, label=False)
    ax2.axvline(160, color="#999999", ls=":", lw=0.8, zorder=1)
    ax2.text(158, 71, "baseline training\n(160 full-model epochs)", ha="right", va="bottom", fontsize=6,
             color=S.INK)
    ax.set_xlabel("Epoch of recovery training")
    ax2.set_xlabel(f"Cumulative compute (full-model epoch equiv.;\n1 epoch at 50% = {rel:.2f})")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(handles=handles, loc="lower right", handlelength=2.6)   # same handles and size as F1
    return S.save(fig, FIGURES, "F6_training_curves_st50")


# ---------------------------------------------------------------- F7: global vs layer-wise at 95%

def f7(df: pd.DataFrame) -> list[str]:
    """Extension: 95% unstructured, global vs layer-wise, one point per seed, matching seeds joined by a thin line.
    FT-rewind-160 has no global counterpart and is left out."""
    ul = df[df["type"] == "ul"]
    if ul.empty:
        return []
    un = df[(df["type"] == "un") & (df["ratio"] == 95)]
    conds = [c for c in S.COND_ORDER if c != "ftrw160" and (c in set(ul["condition"]) or c in set(un["condition"]))]
    base = baseline_stats(df)
    mk = masks_95()
    ch = {} if mk is None else {int(r.seed): int(r.informative_into_classifier) for r in mk.itertuples()
                                if r.type == "un"}
    fig, ax = plt.subplots(figsize=(S.SINGLE_COL[0] + 1.1, 2.8))
    sty = {"un": {"color": S.PURPLE, "marker": "o", "label": "Global (protocol)", "dx": -0.17},
           "ul": {"color": S.AMBER, "marker": "s", "label": "Layer-wise (ext.)", "dx": 0.17}}
    ax.axhline(10, color=S.GRAY, ls=":", lw=0.9, zorder=1)
    ax.text(0.5, 11.0, "chance 10%", ha="center", va="bottom", fontsize=6, color=S.INK)   # empty column gap
    for i, cond in enumerate(conds):
        a = un[un["condition"] == cond].set_index("seed")["acc_fp32"]
        b = ul[ul["condition"] == cond].set_index("seed")["acc_fp32"]
        for s in sorted(set(a.index) & set(b.index)):
            ax.plot([i + sty["un"]["dx"], i + sty["ul"]["dx"]], [a[s], b[s]], color="#BBBBBB", lw=0.7, zorder=1)
        for kind, ser in (("un", a), ("ul", b)):
            st = sty[kind]
            ax.scatter(np.full(len(ser), i + st["dx"]), ser.values, marker=st["marker"], s=26, color=st["color"],
                       edgecolor="white", linewidth=0.6, zorder=3, label=st["label"] if i == 0 else None)
        if i == 0:   # masks are shared across conditions: label the leftmost global points only
            for s, v in a.items():
                if int(s) in ch:
                    ax.text(i + sty["un"]["dx"] - 0.1, v, f"s{int(s)}: {ch[int(s)]} ch", ha="right", va="center",
                            fontsize=6, color=S.INK)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([S.COND[c]["label"] for c in conds])
    ax.tick_params(axis="x", pad=11)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for i in range(len(conds)):   # sub-labels anchored away from the column centre so they never overlap
        ax.text(i - 0.04, -0.035, "global", transform=tr, ha="right", va="top", fontsize=5.2, color="#555555")
        ax.text(i + 0.04, -0.035, "layer-wise", transform=tr, ha="left", va="top", fontsize=5.2, color="#555555")
    ax.set_xlim(-0.95, len(conds) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy at 95% sparsity (%)")
    _baseline([ax], base, where="above-left")
    ax.legend(loc="center left", bbox_to_anchor=(0.30, 0.30), handletextpad=0.3, fontsize=6.5)
    return S.save(fig, FIGURES, "F7_layerwise_vs_global_95")


def main() -> None:
    S.apply()
    df = runs()
    out = []
    out += f_acc_vs_ratio(df, "st", "F1_structured_acc_vs_ratio", "Filters removed per layer (%)")
    out += f_acc_vs_ratio(df, "un", "F2_unstructured_acc_vs_ratio", "Global weight sparsity (%)")  # not in paper
    out += f3_gap(df)
    dep = deploy()
    if dep is not None:
        out += f4_deploy(df, dep)
    out += f6(df, histories())
    out += f7(df)
    print(f"{len(out)} figure files written" + ("" if dep is not None else " (F4 waits for deploy.csv)"))


if __name__ == "__main__":
    main()
