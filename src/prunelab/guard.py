"""Job time guard. The clock is injectable so tests can use a fake one."""
from __future__ import annotations

import time
from typing import Callable

from . import config as C


class TimeGuard:
    def __init__(self, start_time: float, budget_s: float = C.JOB_TIME_BUDGET_H * 3600,
                 margin_s: float = C.SAFETY_MARGIN_MIN * 60, clock: Callable[[], float] = time.time):
        self.start_time = float(start_time)
        self.budget_s = float(budget_s)
        self.margin_s = float(margin_s)
        self.clock = clock

    def elapsed(self) -> float:
        return self.clock() - self.start_time

    def remaining(self) -> float:
        return self.budget_s - self.elapsed()

    def can_start(self, est_duration_s: float) -> bool:
        """Start a run only if elapsed + estimated duration + margin <= budget."""
        return self.elapsed() + est_duration_s + self.margin_s <= self.budget_s

    def can_make_progress(self) -> bool:
        """Used when nothing fits: worth starting a run that will PAUSE?"""
        return self.remaining() - self.margin_s >= C.MIN_USEFUL_START_S

    def should_pause(self, epoch_time_s: float) -> bool:
        """After an epoch: pause if another epoch (with slack) would cross the budget minus margin."""
        lookahead = max(epoch_time_s * C.PAUSE_EPOCH_FACTOR, C.PAUSE_MIN_LOOKAHEAD_S)
        return self.elapsed() + lookahead + self.margin_s > self.budget_s

    def to_dict(self) -> dict:
        return {"start_time": self.start_time, "budget_s": self.budget_s, "margin_s": self.margin_s}
