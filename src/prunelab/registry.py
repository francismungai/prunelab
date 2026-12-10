"""The experiment grid. This module is the only place where the set of runs is defined."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from . import config as C

ID_RE = re.compile(r"^(c10)_(vgg16)_s(\d+)_(base|st(\d+)_(\w+)|(un|ul)(\d+)_(\w+))$")
UNSTRUCT_KINDS = ("un", "ul")   # un = global magnitude, ul = layer-wise magnitude (extension)


@dataclass
class RunSpec:
    run_id: str
    seed: int
    kind: str                    # "base" | "st" | "un" | "ul"
    ratio: Optional[int]         # % filters (st) or % weights (un) removed
    condition: str               # base | ftsmall | ftlarge | scrE | scrB | ftrw160
    tier: str                    # A | B | C | D (extension) | E (post-hoc follow-ups)
    deps: List[str] = field(default_factory=list)
    cell_id: Optional[str] = None
    epochs: int = 0              # expected; Scratch-B resolved from the pruned cell at run time
    epochs_uncapped: Optional[int] = None
    est_seconds: float = 0.0
    smoke: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def base_id(seed: int) -> str:
    return f"{C.DATASET}_{C.ARCH}_s{seed}_base"


def cell_id(seed: int, kind: str, ratio: int) -> str:
    return f"{C.DATASET}_{C.ARCH}_s{seed}_{kind}{ratio}"


def run_id(seed: int, kind: str, ratio: Optional[int] = None, condition: str = "base") -> str:
    if kind == "base":
        return base_id(seed)
    return f"{cell_id(seed, kind, ratio)}_{condition}"


def parse_run_id(rid: str) -> dict:
    m = ID_RE.match(rid)
    if not m:
        raise ValueError(f"bad run id {rid!r}")
    seed = int(m.group(3))
    if m.group(4) == "base":
        return {"seed": seed, "kind": "base", "ratio": None, "condition": "base"}
    if m.group(5):
        return {"seed": seed, "kind": "st", "ratio": int(m.group(5)), "condition": m.group(6)}
    return {"seed": seed, "kind": m.group(7), "ratio": int(m.group(8)), "condition": m.group(9)}


# ---------------------------------------------------------------- estimates

@lru_cache(maxsize=None)
def _struct_macs_ratio(ratio: int) -> float:
    """MACs_pruned / MACs_full for the expected structured cfg (deterministic from the ratio)."""
    from .measure import count_macs
    from .models import VGG
    from .prune import expected_struct_cfg
    full, _ = count_macs(VGG(init_weights=False))
    pr, _ = count_macs(VGG(expected_struct_cfg(ratio), init_weights=False))
    return pr / full


def load_timing(path: Optional[Path] = None) -> Optional[dict]:
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "results" / "raw" / "timing.json"
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def sec_per_epoch(kind: str, ratio: Optional[int], timing: Optional[dict]) -> float:
    spe = (timing or {}).get("sec_per_epoch", {})
    full = float(spe.get("full", C.DEFAULT_SEC_PER_EPOCH_FULL))
    if kind == "st":
        key = f"st{ratio}"
        if key in spe:
            return float(spe[key])
        # placeholder until measured: small nets do not speed up linearly
        return full * max(0.3, _struct_macs_ratio(ratio) ** 0.7)
    if kind in UNSTRUCT_KINDS:
        return float(spe.get("un", full * 1.05))  # mask multiply overhead
    return full


def scratch_b_estimate(kind: str, ratio: int) -> tuple[int, int]:
    from .schedules import scratch_b_epochs
    if kind == "st":
        return scratch_b_epochs(1.0, _struct_macs_ratio(ratio))
    # unstructured: depends on the realised per-layer densities; assume dense-MAC reduction 1/(1-s)
    return scratch_b_epochs(1.0, max(1e-6, 1.0 - ratio / 100.0))


def estimate_seconds(spec: RunSpec, timing: Optional[dict]) -> float:
    spe = sec_per_epoch(spec.kind, spec.ratio, timing)
    eval_s = float((timing or {}).get("sec_per_eval", C.DEFAULT_SEC_PER_EVAL))
    n_evals = spec.epochs // C.EVAL_EVERY + 1
    overhead = 60.0  # model build, cudnn autotune, final measurements
    return spec.epochs * spe + n_evals * eval_s + overhead


# ---------------------------------------------------------------- grid

def _mk(seed: int, kind: str, ratio: Optional[int], cond: str, tier: str, timing) -> RunSpec:
    from .schedules import default_epochs
    rid = run_id(seed, kind, ratio, cond)
    deps = [] if kind == "base" else [base_id(seed)]
    cid = None if kind == "base" else cell_id(seed, kind, ratio)
    unc = None
    if cond == "scrB":
        epochs, unc = scratch_b_estimate(kind, ratio)
    else:
        epochs = default_epochs(cond)
    s = RunSpec(rid, seed, kind, ratio, cond, tier, deps, cid, epochs, unc)
    s.est_seconds = estimate_seconds(s, timing)
    return s


def build_registry(timing: Optional[dict] = None, include_tier_c: bool = True) -> List[RunSpec]:
    runs: List[RunSpec] = []
    for seed in C.CORE_SEEDS:
        runs.append(_mk(seed, "base", None, "base", "A", timing))
    for seed in C.CORE_SEEDS:
        for r in C.STRUCT_RATIOS:
            for cond in C.STRUCT_CONDITIONS:
                runs.append(_mk(seed, "st", r, cond, "A", timing))
    for seed in C.CORE_SEEDS:
        for r in C.UNSTRUCT_SPARSITIES:
            for cond in C.UNSTRUCT_CONDITIONS:
                runs.append(_mk(seed, "un", r, cond, "B", timing))
    if include_tier_c:
        # tier C order: seed 2 structured (needs its own baseline), then unstructured scrB.
        s = C.TIER_C_SEED
        runs.append(_mk(s, "base", None, "base", "C", timing))
        for r in C.TIER_C_SEED2_UNSTRUCT:
            for cond in C.UNSTRUCT_CONDITIONS:
                runs.append(_mk(s, "un", r, cond, "C", timing))
        for r in C.STRUCT_RATIOS:
            for cond in C.STRUCT_CONDITIONS:
                runs.append(_mk(s, "st", r, cond, "C", timing))
        for seed in C.TIER_C_UNSTRUCT_SCRB_SEEDS:
            for r in C.UNSTRUCT_SPARSITIES:
                runs.append(_mk(seed, "un", r, "scrB", "C", timing))
        # tier D (extension): layer-wise unstructured control for the 95% collapse
        for seed in C.LAYERWISE_SEEDS:
            for r in C.LAYERWISE_SPARSITIES:
                for cond in C.LAYERWISE_CONDITIONS:
                    runs.append(_mk(seed, "ul", r, cond, "D", timing))
        # tier E (post-hoc follow-ups): layer-wise 95% Scratch-B (J08), then
        # FT-rewind-160 on structured 30/50/70% and layer-wise 95% (J09).
        for seed in C.TIER_E_SEEDS:
            for r in C.LAYERWISE_SPARSITIES:
                for cond in C.TIER_E_LAYERWISE_CONDITIONS:
                    runs.append(_mk(seed, "ul", r, cond, "E", timing))
        for seed in C.TIER_E_SEEDS:
            for r in C.FTREWIND_STRUCT_RATIOS:
                runs.append(_mk(seed, "st", r, "ftrw160", "E", timing))
            for r in C.FTREWIND_LAYERWISE_SPARSITIES:
                runs.append(_mk(seed, "ul", r, "ftrw160", "E", timing))
    return runs


def registry_by_id(timing: Optional[dict] = None) -> Dict[str, RunSpec]:
    return {r.run_id: r for r in build_registry(timing)}


def get_run(rid: str, timing: Optional[dict] = None) -> RunSpec:
    reg = registry_by_id(timing)
    if rid not in reg:
        raise KeyError(f"{rid} is not in the registry")
    return reg[rid]


def with_smoke(spec: RunSpec, epochs: int) -> RunSpec:
    return replace(spec, epochs=epochs, smoke=True)
