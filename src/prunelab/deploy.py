"""Per-model deployment measurements: INT8 PTQ, accuracy on CPU, size, latency."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from . import config as C
from .checkpoint import torch_load
from .data import CIFAR10Device
from .latency import measure_latency
from .measure import size_bytes
from .models import VGG
from .quantize import quantize_ptq_fx


def load_final_model(final_path: Path | str) -> nn.Module:
    ck = torch_load(final_path)
    m = VGG(ck["cfg"], init_weights=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.eval()


@torch.inference_mode()
def eval_cpu(model: nn.Module, data: CIFAR10Device, max_images: Optional[int] = None) -> float:
    model.eval()
    correct = total = 0
    for x, y in data.test_batches(500):
        x = x.cpu().contiguous()
        y = y.cpu()
        out = model(x)
        correct += int((out.argmax(1) == y).sum())
        total += y.numel()
        if max_images and total >= max_images:
            break
    return 100.0 * correct / max(total, 1)


def deploy_model(model: nn.Module, data: CIFAR10Device, engine: Optional[str] = None,
                 threads: int = C.LAT_THREADS, warmup: int = C.LAT_WARMUP, iters: int = C.LAT_ITERS,
                 calib_batches: int = C.CALIB_BATCHES, max_eval_images: Optional[int] = None,
                 measure_lat: bool = True) -> dict:
    """Quantize `model` (no prune hooks) and return accuracy, size and (optionally) latency for both."""
    model = model.cpu().eval().to(memory_format=torch.contiguous_format)
    q, engine = quantize_ptq_fx(model, data.calib_batches(calib_batches), engine)
    raw32, gz32 = size_bytes(model.state_dict())
    raw8, gz8 = size_bytes(q.state_dict())
    row = {"engine": engine, "acc_fp32_cpu": eval_cpu(model, data, max_eval_images),
           "acc_int8": eval_cpu(q, data, max_eval_images), "size_fp32": raw32, "size_fp32_gz": gz32,
           "size_int8": raw8, "size_int8_gz": gz8}
    if measure_lat:
        l32 = measure_latency(model, threads, warmup, iters)
        l8 = measure_latency(q, threads, warmup, iters)
        row.update({"lat_fp32_med": l32["median_ms"], "lat_fp32_p90": l32["p90_ms"],
                    "lat_int8_med": l8["median_ms"], "lat_int8_p90": l8["p90_ms"], "threads": threads})
    return row
