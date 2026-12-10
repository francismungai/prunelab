"""Learning-rate schedules per condition.

| condition | epochs (default) | schedule                                                         | stepped per |
| base      | 160              | LR 0.1, x0.1 at 50% / 75% of epochs (= 80, 120)                  | epoch       |
| ftsmall   | 40               | constant 0.001                                                   | epoch       |
| ftlarge   | 40               | OneCycleLR max 0.1, pct 0.3, cos, div 25, final_div 1e4          | batch       |
| scrE/scrB | 160 / Scratch-B  | LR 0.1, x0.1 at 50% / 75% of epochs                              | epoch       |
| ftrw160   | 160              | same as scrE, but starting from the inherited pruned weights     | epoch       |

OneCycleLR is built with cycle_momentum=False so momentum stays 0.9 like every other condition
(only the starting weights and the LR schedule differ between conditions).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from . import config as C


@dataclass
class ScheduleInfo:
    condition: str
    epochs: int
    initial_lr: float
    per_batch: bool
    milestones: List[int]      # epoch counts after which LR drops (step schedules); [] otherwise
    description: str


def step_milestones(epochs: int) -> List[int]:
    return [int(epochs * f) for f in C.STEP_MILESTONE_FRACS]


def initial_lr(condition: str) -> float:
    if condition == "base":
        return C.BASE_LR
    if condition == "ftsmall":
        return C.FTSMALL_LR
    if condition == "ftlarge":
        return C.FTLARGE_MAX_LR / C.FTLARGE_DIV_FACTOR
    if condition in ("scrE", "scrB", "ftrw160"):
        return C.SCRATCH_LR
    raise ValueError(f"unknown condition {condition!r}")


STEP_CONDITIONS = ("base", "scrE", "scrB", "ftrw160")


def default_epochs(condition: str) -> int:
    return {"base": C.BASE_EPOCHS, "ftsmall": C.FT_EPOCHS, "ftlarge": C.FT_EPOCHS,
            "scrE": C.SCRATCH_EPOCHS, "ftrw160": C.FTREWIND_EPOCHS}[condition]


def build_scheduler(optimizer: torch.optim.Optimizer, condition: str, epochs: int, steps_per_epoch: int):
    """Return (scheduler, ScheduleInfo). The optimizer must have been created with lr=initial_lr(condition)."""
    if condition in STEP_CONDITIONS:
        ms = step_milestones(epochs)
        sched = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=ms, gamma=C.LR_GAMMA)
        lr0 = C.BASE_LR if condition == "base" else C.SCRATCH_LR
        info = ScheduleInfo(condition, epochs, lr0, False, ms,
                            f"step: lr {lr0}, x{C.LR_GAMMA} after epochs {ms} of {epochs}")
    elif condition == "ftsmall":
        sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_const_one)
        info = ScheduleInfo(condition, epochs, C.FTSMALL_LR, False, [],
                            f"constant lr {C.FTSMALL_LR} for {epochs} epochs")
    elif condition == "ftlarge":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=C.FTLARGE_MAX_LR, total_steps=epochs * steps_per_epoch,
            pct_start=C.FTLARGE_PCT_START, anneal_strategy="cos", div_factor=C.FTLARGE_DIV_FACTOR,
            final_div_factor=C.FTLARGE_FINAL_DIV_FACTOR, cycle_momentum=False)
        info = ScheduleInfo(condition, epochs, initial_lr("ftlarge"), True, [],
                            f"OneCycleLR max_lr {C.FTLARGE_MAX_LR}, pct_start {C.FTLARGE_PCT_START}, cos, "
                            f"div {C.FTLARGE_DIV_FACTOR}, final_div {C.FTLARGE_FINAL_DIV_FACTOR}, "
                            f"{epochs}x{steps_per_epoch} steps, momentum fixed 0.9")
    else:
        raise ValueError(f"unknown condition {condition!r}")
    return sched, info


def _const_one(_epoch: int) -> float:  # module-level so the scheduler state_dict stays picklable
    return 1.0


def scratch_b_epochs(macs_full: float, macs_pruned: float) -> tuple[int, int]:
    """Scratch-B: min(round(160 * MACs_full / MACs_pruned), 320). Returns (capped, uncapped).

    Rounds half up (not Python's banker's rounding) so the rule is unambiguous.
    """
    if macs_pruned <= 0:
        raise ValueError("macs_pruned must be > 0")
    uncapped = int(C.SCRATCH_B_BASE_EPOCHS * macs_full / macs_pruned + 0.5)
    return min(uncapped, C.SCRATCH_B_CAP), uncapped
