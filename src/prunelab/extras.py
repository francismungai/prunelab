"""Job extras: epoch-timing benchmark and a quantization/latency code-path check (J00).

    python -m prunelab.extras timing --out <dir> [--device cuda] [--steps 50 --warmup 20]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import config as C
from .checkpoint import atomic_write_json, read_json
from .data import CIFAR10Device
from .models import VGG
from .prune import apply_masks, compute_unstructured_masks, expected_struct_cfg
from .schedules import initial_lr
from .train import now_iso
from .version import get_code_version


def _bench_train(model, data: CIFAR10Device, device: torch.device, steps: int, warmup: int) -> float:
    amp = device.type == "cuda"
    model = model.to(device).to(memory_format=torch.channels_last).train()
    opt = torch.optim.SGD(model.parameters(), lr=initial_lr("base"), momentum=C.MOMENTUM, weight_decay=C.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    def cycle():
        ep = 0
        while True:
            yield from data.train_batches(seed=0, epoch=ep, batch_size=C.BATCH_SIZE)
            ep += 1

    it = cycle()

    def step():
        _, x, y = next(it)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(warmup):
        step()
    if amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    if amp:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps


def _bench_eval(model, data: CIFAR10Device, device: torch.device) -> float:
    from .train import evaluate
    amp = device.type == "cuda"
    evaluate(model, data, device, amp)
    if amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    evaluate(model, data, device, amp)
    if amp:
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def run_timing(out: Path, device: str = "cuda", steps: int = 50, warmup: int = 20, job_id: str | None = None,
               n_train: int = C.N_TRAIN_FULL, n_test: int = C.N_TEST_FULL) -> dict:
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = C.CUDNN_BENCHMARK
    data = CIFAR10Device.synthetic(n_train, n_test, device=dev)
    steps_per_epoch = math.ceil(C.N_TRAIN_FULL / C.BATCH_SIZE)
    archs = {"full": lambda: VGG()}
    for r in C.STRUCT_RATIOS:
        archs[f"st{r}"] = (lambda r=r: VGG(expected_struct_cfg(r)))
    archs["un"] = lambda: apply_masks(VGG(), compute_unstructured_masks(VGG(), 80))
    per_step, eval_s = {}, None
    for name, mk in archs.items():
        torch.manual_seed(0)
        m = mk()
        per_step[name] = _bench_train(m, data, dev, steps, warmup)
        if name == "full":
            eval_s = _bench_eval(m, data, dev) * (C.N_TEST_FULL / max(n_test, 1))
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    res = {"job_id": job_id, "measured_at": now_iso(), "code_version": get_code_version(),
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "torch": torch.__version__, "method": f"isolated single device, synthetic full-size data on device, "
                                                 f"{warmup} warm-up + {steps} timed steps, extrapolated",
           "steps_per_epoch": steps_per_epoch, "sec_per_step": per_step,
           "sec_per_epoch": {k: round(v * steps_per_epoch, 3) for k, v in per_step.items()},
           "sec_per_eval": round(eval_s or 0.0, 3)}
    atomic_write_json(Path(out) / "timing.json", res)
    print(f"[timing] {res['device']}: " + ", ".join(f"{k}={v:.1f}s/epoch" for k, v in res["sec_per_epoch"].items()),
          flush=True)
    return res


def run_deploy_check(out: Path, data: CIFAR10Device, run_ids: list[str], warmup: int = 10, iters: int = 50,
                     max_eval_images: int = 1000) -> dict:
    """Exercise the INT8/latency path on a few trained models (numbers are not the C01 measurements)."""
    from .deploy import deploy_model, load_final_model
    from .quantize import pick_engine
    res = {"measured_at": now_iso(), "torch": torch.__version__,
           "supported_engines": list(torch.backends.quantized.supported_engines), "models": {}}
    for rid in run_ids:
        fp = Path(out) / "runs" / rid / "final.pt"
        if not fp.is_file():
            continue
        try:
            row = deploy_model(load_final_model(fp), data, engine=pick_engine(), warmup=warmup, iters=iters,
                               calib_batches=2, max_eval_images=max_eval_images)
            res["models"][rid] = row
            print(f"[deploy_check] {rid}: {row}", flush=True)
        except Exception as e:  # noqa: BLE001 - report, never crash the job
            res["models"][rid] = {"error": repr(e)[:500]}
            print(f"[deploy_check] {rid}: ERROR {e!r}", flush=True)
    atomic_write_json(Path(out) / "deploy_check.json", res)
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["timing"])
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--n-train", type=int, default=C.N_TRAIN_FULL)
    p.add_argument("--n-test", type=int, default=C.N_TEST_FULL)
    p.add_argument("--job-id", default=None)
    a = p.parse_args(argv)
    run_timing(Path(a.out), a.device, a.steps, a.warmup, a.job_id, a.n_train, a.n_test)
    return 0


if __name__ == "__main__":
    sys.exit(main())
