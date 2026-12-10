"""Execute one run on one device (subprocess entry point).

Also usable stand-alone (e.g. Colab fallback):
    python -m prunelab.worker --run-id c10_vgg16_s0_st50_scrB --out ./out --cell-dir <pruned/cell> \
        --resume-from <path/to/last.pt> --device cuda
"""
from __future__ import annotations

import argparse
import platform
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import torch

from . import config as C
from .checkpoint import append_jsonl, atomic_write_text, read_json
from .data import CIFAR10Device
from .guard import TimeGuard
from .models import VGG, load_arch
from .prune import apply_masks, load_masks, read_prune_info
from .registry import RunSpec, get_run, with_smoke
from .train import TrainSettings, now_iso, train_run, write_status
from .version import get_code_version

_STOP = {"flag": False}


def _on_signal(signum, _frame):
    _STOP["flag"] = True


def env_info() -> dict:
    import os
    d = {"platform": os.environ.get("PRUNELAB_PLATFORM", "kaggle" if C.on_kaggle() else "local"),
         "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
         "host": platform.node(), "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None}
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
    return d


def make_builder(spec: RunSpec, cell_dir: Path | None):
    """Return a zero-arg function that builds the run's starting model (called after seeding)."""
    if spec.kind == "base":
        return lambda: VGG()
    assert cell_dir is not None, f"{spec.run_id} needs a pruned cell"
    init = cell_dir / "pruned_init.pt"
    if spec.kind == "st":
        cfg = load_arch(cell_dir / "arch.json")
        if spec.condition.startswith("ft"):
            def b():
                m = VGG(cfg, init_weights=False)
                m.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
                return m
            return b
        return lambda: VGG(cfg)
    masks = load_masks(cell_dir / "mask.pt")
    if spec.condition.startswith("ft"):
        def b():
            m = VGG(init_weights=False)
            m.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
            return apply_masks(m, masks)
        return b
    return lambda: apply_masks(VGG(), masks)


def resolve_epochs(spec: RunSpec, cell_info: dict | None) -> tuple[int, int | None]:
    if spec.smoke:
        return spec.epochs, (cell_info or {}).get("scrB_epochs_uncapped") if spec.condition == "scrB" else None
    if spec.condition == "scrB":
        return int(cell_info["scrB_epochs"]), int(cell_info["scrB_epochs_uncapped"])
    return spec.epochs, None


def run_one(args) -> int:
    spec = get_run(args.run_id)
    if args.smoke_epochs:
        spec = with_smoke(spec, args.smoke_epochs)
    out = Path(args.out)
    run_dir = out / "runs" / spec.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = out / "job_log.jsonl"
    cell_dir = Path(args.cell_dir) if args.cell_dir else None
    cell_info = read_prune_info(cell_dir) if cell_dir else None

    if args.resume_from and not (run_dir / "last.pt").exists():
        src = Path(args.resume_from)
        shutil.copy2(src, run_dir / "last.pt")
        for f in ("meta.json", "history.csv", "status.json"):
            if (src.parent / f).is_file() and not (run_dir / f).exists():
                shutil.copy2(src.parent / f, run_dir / f)
    if cell_dir is not None:
        for f in ("arch.json", "mask.pt"):
            if (cell_dir / f).is_file() and not (run_dir / f).exists():
                shutil.copy2(cell_dir / f, run_dir / f)

    epochs, uncapped = resolve_epochs(spec, cell_info)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = C.CUDNN_BENCHMARK

    if args.fake_data:
        data = CIFAR10Device.synthetic(args.n_train or 256, args.n_test or 128, device=device)
    else:
        data = CIFAR10Device.from_torchvision(args.data_dir, device=device, n_train=args.n_train or None,
                                              n_test=args.n_test or None, download=False)
    s = TrainSettings(run_id=spec.run_id, condition=spec.condition, epochs=epochs, seed=spec.seed, device=device,
                      unstructured=spec.kind in ("un", "ul"))
    meta = {"run": spec.to_dict(), "epochs": epochs, "epochs_uncapped": uncapped, "parent_run": (spec.deps or [None])[0],
            "cell_id": spec.cell_id, "cell_info": cell_info, "job_id": args.job_id, "gpu_index": args.gpu_index,
            "code_version": get_code_version(), "env": env_info(), "seed": spec.seed, "smoke": spec.smoke,
            "hparams": {"batch_size": C.BATCH_SIZE, "momentum": C.MOMENTUM, "weight_decay": C.WEIGHT_DECAY,
                        "augment": "random crop 32 pad 4 (zero) + hflip", "mean": C.CIFAR10_MEAN, "std": C.CIFAR10_STD}}
    guard = TimeGuard(args.job_start, args.budget_s) if args.job_start else None
    append_jsonl(log_path, {"t": now_iso(), "event": "start", "run_id": spec.run_id, "gpu": args.gpu_index,
                            "epochs": epochs})
    t0 = time.time()
    try:
        res = train_run(make_builder(spec, cell_dir), s, data, run_dir, meta=meta, guard=guard,
                        stop_flag=lambda: _STOP["flag"], log=lambda m: print(m, flush=True))
    except Exception:  # noqa: BLE001 - a crash marks this run FAILED; the runner continues
        tb = traceback.format_exc()
        atomic_write_text(run_dir / "error.txt", tb)
        st = read_json(run_dir / "status.json", {}) or {}
        write_status(run_dir, "FAILED", int(st.get("epochs_done", 0) or 0), epochs, run_id=spec.run_id,
                     error=tb.strip().splitlines()[-1][:300])
        append_jsonl(log_path, {"t": now_iso(), "event": "failed", "run_id": spec.run_id, "gpu": args.gpu_index,
                                "error": tb.strip().splitlines()[-1][:300]})
        print(tb, file=sys.stderr, flush=True)
        return 1
    append_jsonl(log_path, {"t": now_iso(), "event": res["status"].lower(), "run_id": spec.run_id,
                            "gpu": args.gpu_index, "epochs_done": res["epochs_done"],
                            "session_s": round(time.time() - t0, 1), "acc_fp32": res.get("acc_fp32")})
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out", required=True, help="job output dir (run folder = <out>/runs/<run_id>)")
    p.add_argument("--cell-dir", default=None)
    p.add_argument("--resume-from", default=None, help="path to a last.pt to resume from")
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpu-index", type=int, default=None)
    p.add_argument("--job-id", default=None)
    p.add_argument("--job-start", type=float, default=None)
    p.add_argument("--budget-s", type=float, default=C.JOB_TIME_BUDGET_H * 3600)
    p.add_argument("--smoke-epochs", type=int, default=0)
    p.add_argument("--n-train", type=int, default=0)
    p.add_argument("--n-test", type=int, default=0)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--fake-data", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    return run_one(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
