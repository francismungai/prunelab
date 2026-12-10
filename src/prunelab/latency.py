"""CPU latency protocol: batch 1, fixed threads, inference_mode, warm-up then timed runs."""
from __future__ import annotations

import random
import statistics
import time
from typing import Callable, Dict, List

import torch
import torch.nn as nn

from . import config as C


def _percentile(xs: List[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def measure_latency(model: nn.Module, threads: int = C.LAT_THREADS, warmup: int = C.LAT_WARMUP,
                    iters: int = C.LAT_ITERS) -> Dict[str, float]:
    torch.set_num_threads(threads)
    model = model.eval()
    x = torch.randn(C.INPUT_SHAPE)
    times_ns: List[int] = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            model(x)
            times_ns.append(time.perf_counter_ns() - t0)
    ms = [t / 1e6 for t in times_ns]
    return {"median_ms": statistics.median(ms), "p90_ms": _percentile(ms, 0.9), "threads": threads,
            "warmup": warmup, "iters": iters}


def latency_sweep(models: Dict[str, Callable[[], nn.Module]], threads: int = C.LAT_THREADS,
                  passes: int = C.LAT_PASSES, warmup: int = C.LAT_WARMUP, iters: int = C.LAT_ITERS,
                  seed: int = 0) -> List[dict]:
    """Measure every model `passes` times, each pass in a freshly shuffled order. Returns raw rows."""
    rng = random.Random(seed)
    rows = []
    names = list(models)
    for p in range(passes):
        order = names[:]
        rng.shuffle(order)
        for pos, name in enumerate(order):
            r = measure_latency(models[name](), threads=threads, warmup=warmup, iters=iters)
            rows.append({"name": name, "pass": p, "order": pos, **r})
    return rows
