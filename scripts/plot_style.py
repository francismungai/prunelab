"""One matplotlib style for every figure.

Colours are colour-blind safe (simulated CVD: OKLab ΔE ≥ 10 between neighbours; contrast ≥ 3:1 on white):
- condition: ORANGE = inherited weights (FT-small, FT-large), BLUE = scratch (Scratch-E, Scratch-B);
  solid = large LR / Scratch-B, dashed = small LR / Scratch-E. Markers differ per condition as well, so
  identity never depends on colour alone.
- pruning type (F4 deployment, F7): GREEN = structured, PURPLE (magenta) = unstructured global, AMBER = layer-wise.
- FT-rewind-160 (post-hoc) is BROWN (a dark shade of the inherited-weights orange), dash-dot, larger plus-marker.
No titles inside figures (captions live in the paper). Sized for a single column (3.4 in wide).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORANGE = "#D55E00"
BLUE = "#0072B2"
GREEN = "#117733"
PURPLE = "#AA4499"
# Layer-wise extension (F4, F7). GOLD #8C6D00 failed next to GREEN (OKLab ΔE×100 normal 13.5 < 15, protan 2.6);
# INDIGO #332288 passed the numbers but reads as "another purple" next to the magenta global points. AMBER vs GREEN:
# normal 23.5 / protan 8.8 / deutan 17.7 / tritan 27.5; vs PURPLE: 24.7 / 24.6 / 22.4 / 11.1; contrast on white 3.3.
AMBER = "#C77C02"
# FT-rewind-160: dark brown-orange, same family as ORANGE (inherited weights). vs ORANGE: normal 17.2 / protan 14.9 /
# deutan 17.4 / tritan 17.7; vs BLUE: 26.5 / 25.0 / 22.7 / 26.1; contrast on white 7.7.
BROWN = "#8C3B00"
GRAY = "#6B6B6B"
INK = "#222222"

COND = {  # condition -> label, colour, linestyle, marker, filled marker
    "ftsmall": {"label": "FT-small", "color": ORANGE, "ls": "--", "marker": "o"},
    "ftlarge": {"label": "FT-large", "color": ORANGE, "ls": "-", "marker": "s"},
    # post-hoc: inherited weights (orange) + the Scratch-E schedule; dash-dot + its own marker
    "ftrw160": {"label": "FT-rewind-160", "color": BROWN, "ls": "-.", "marker": "P", "ms": 6.0},
    "scrE": {"label": "Scratch-E", "color": BLUE, "ls": "--", "marker": "^"},
    "scrB": {"label": "Scratch-B", "color": BLUE, "ls": "-", "marker": "D"},
}
COND_ORDER = ["ftsmall", "ftlarge", "ftrw160", "scrE", "scrB"]
INHERITED = ("ftsmall", "ftlarge", "ftrw160")
TYPE = {"st": {"label": "Structured (filters)", "color": GREEN},
        "un": {"label": "Unstructured, global (weights)", "color": PURPLE},
        "ul": {"label": "Unstructured, layer-wise (ext.)", "color": AMBER}}
MS = 4.5   # default marker size (points); COND[c]["ms"] overrides


def ms(cond: str) -> float:
    return COND[cond].get("ms", MS)


def cond_handle(cond: str, label: str | None = None, lw: float = 1.5):
    """Legend handle for a condition: the same line style, colour and marker in every figure (F1, F3, F6)."""
    from matplotlib.lines import Line2D
    st = COND[cond]
    return Line2D([], [], color=st["color"], ls=st["ls"], lw=lw, marker=st["marker"], markersize=ms(cond),
                  markeredgecolor="white", markeredgewidth=0.6, label=label or st["label"])

SINGLE_COL = (3.4, 2.5)
DOUBLE_PANEL = (6.9, 2.6)


def apply() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "font.family": "DejaVu Sans", "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": "#E3E3E3", "grid.linewidth": 0.5, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
    })


def save(fig, out_dir, name: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        # no creation date in the PDF, so regenerating an unchanged figure gives an identical file
        fig.savefig(p, metadata={"CreationDate": None} if ext == "pdf" else None)
        paths.append(str(p))
    plt.close(fig)
    return paths
