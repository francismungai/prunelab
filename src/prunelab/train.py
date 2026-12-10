"""Training loop with checkpoint/resume, PAUSE and final export."""
from __future__ import annotations

import copy
import csv
import io
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .checkpoint import (atomic_torch_save, atomic_write_bytes, atomic_write_json, atomic_write_text,
                         capture_rng_state, read_json, restore_rng_state, seed_everything, torch_load)
from .data import CIFAR10Device
from .guard import TimeGuard
from .measure import model_report
from .models import cfg_from_model
from .prune import remove_masks, weight_sparsity
from .schedules import build_scheduler, initial_lr

HISTORY_FIELDS = ["epoch", "lr", "train_loss", "train_acc", "test_acc", "epoch_time_s"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class TrainSettings:
    run_id: str
    condition: str
    epochs: int
    seed: int
    device: str = "cpu"
    batch_size: int = C.BATCH_SIZE
    momentum: float = C.MOMENTUM
    weight_decay: float = C.WEIGHT_DECAY
    eval_every: int = C.EVAL_EVERY
    ckpt_every: int = C.CKPT_EVERY
    amp: bool = True             # fp16 autocast + GradScaler; only active on CUDA
    channels_last: bool = True
    unstructured: bool = False   # remove masks on export and report sparsity


def write_status(run_dir: Path, status: str, epochs_done: int, epochs_total: int, **extra) -> None:
    prev = read_json(run_dir / "status.json", {}) or {}
    st = {"run_id": extra.pop("run_id", prev.get("run_id")), "status": status, "epochs_done": epochs_done,
          "epochs_total": epochs_total, "started": prev.get("started") or now_iso(), "updated": now_iso()}
    st.update({k: v for k, v in prev.items() if k not in st})
    if status != "FAILED" and "error" in st:   # a failed run that later resumed: keep the old error, labelled
        st["previous_error"] = st.pop("error")
    st.update(extra)
    atomic_write_json(run_dir / "status.json", st)


def write_history(run_dir: Path, history: List[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=HISTORY_FIELDS, lineterminator="\n")
    w.writeheader()
    for row in history:
        w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in HISTORY_FIELDS})
    atomic_write_text(run_dir / "history.csv", buf.getvalue())


@torch.no_grad()
def evaluate(model: nn.Module, data: CIFAR10Device, device: torch.device, amp: bool) -> float:
    was_training = model.training
    model.eval()
    correct = total = 0
    for x, y in data.test_batches():
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        correct += int((out.argmax(1) == y).sum())
        total += y.numel()
    model.train(was_training)
    return 100.0 * correct / max(total, 1)


def train_run(build_model: Callable[[], nn.Module], s: TrainSettings, data: CIFAR10Device, run_dir: Path,
              meta: Optional[dict] = None, guard: Optional[TimeGuard] = None,
              stop_flag: Callable[[], bool] = lambda: False, log: Callable[[str], None] = print) -> dict:
    """Train (or resume) one run in `run_dir`. Returns {"status": DONE|PAUSED, "epochs_done": n}.

    build_model() must return the model in its *starting* state (fresh init / pruned weights, masks
    applied). On resume, the starting state is overwritten from last.pt.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    E = int(s.epochs)
    if (run_dir / "DONE").exists():
        st = read_json(run_dir / "status.json", {}) or {}
        return {"status": "DONE", "epochs_done": st.get("epochs_done", E)}

    device = torch.device(s.device)
    use_amp = bool(s.amp and device.type == "cuda")
    seed_everything(s.seed)
    model = build_model().to(device)
    if s.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=initial_lr(s.condition), momentum=s.momentum,
                          weight_decay=s.weight_decay)
    steps = data.num_batches(s.batch_size)
    sched, sinfo = build_scheduler(opt, s.condition, E, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, start_batch, history, wall_prev = 0, 0, [], 0.0
    partial = {"loss_sum": 0.0, "correct": 0, "seen": 0, "time": 0.0, "lr": None}
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch_load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, start_batch = int(ck["epoch"]), int(ck["batch"])
        history, partial, wall_prev = ck["history"], ck["partial"], float(ck["wall_time_s"])
        restore_rng_state(ck["rng"])
        write_history(run_dir, history)  # drop rows logged after the checkpoint
        log(f"[{s.run_id}] resumed from last.pt at epoch {start_epoch} batch {start_batch}")
    else:
        m = dict(meta or {})
        m.update({"settings": asdict(s), "schedule": asdict(sinfo), "steps_per_epoch": steps,
                  "n_train": data.n_train, "n_test": data.n_test, "amp_fp16": use_amp,
                  "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                  "data_order": "per-epoch torch.Generator seeded from (seed, epoch)",
                  "start_time": now_iso()})
        atomic_write_json(run_dir / "meta.json", m)
        write_history(run_dir, [])

    write_status(run_dir, "RUNNING", start_epoch, E, run_id=s.run_id)
    session_t0 = time.time()

    def wall() -> float:
        return wall_prev + (time.time() - session_t0)

    def save_ckpt(epoch: int, batch: int, part: dict) -> None:
        atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                           "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                           "epoch": epoch, "batch": batch, "history": history, "partial": part,
                           "rng": capture_rng_state(), "wall_time_s": wall(), "run_id": s.run_id,
                           "saved": now_iso()}, last)

    def pause(epoch: int, batch: int, part: dict, why: str) -> dict:
        save_ckpt(epoch, batch, part)
        write_status(run_dir, "PAUSED", epoch, E, reason=why, wall_time_s=wall())
        log(f"[{s.run_id}] PAUSED at epoch {epoch} batch {batch} ({why})")
        return {"status": "PAUSED", "epochs_done": epoch}

    model.train()
    for e in range(start_epoch, E):
        b0 = start_batch if e == start_epoch else 0
        if b0 == 0:
            partial = {"loss_sum": 0.0, "correct": 0, "seen": 0, "time": 0.0, "lr": opt.param_groups[0]["lr"]}
        t_ep = time.time()
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        correct = torch.zeros((), device=device, dtype=torch.int64)
        seen = 0
        for b, x, y in data.train_batches(s.seed, e, s.batch_size, b0):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sinfo.per_batch:
                sched.step()
            loss_sum += loss.detach().double() * y.numel()
            correct += (out.detach().argmax(1) == y).sum()
            seen += y.numel()
            if stop_flag() and b + 1 < steps:
                part = {"loss_sum": partial["loss_sum"] + float(loss_sum), "correct": partial["correct"] + int(correct),
                        "seen": partial["seen"] + seen, "time": partial["time"] + time.time() - t_ep,
                        "lr": partial["lr"]}
                return pause(e, b + 1, part, "signal")
        if not sinfo.per_batch:
            sched.step()
        n_seen = partial["seen"] + seen
        row = {"epoch": e + 1, "lr": partial["lr"],
               "train_loss": (partial["loss_sum"] + float(loss_sum)) / max(n_seen, 1),
               "train_acc": 100.0 * (partial["correct"] + int(correct)) / max(n_seen, 1),
               "test_acc": None,
               "epoch_time_s": round(partial["time"] + time.time() - t_ep, 3)}
        done = e + 1
        if done % s.eval_every == 0 or done == E:
            row["test_acc"] = evaluate(model, data, device, use_amp)
        history.append(row)
        write_history(run_dir, history)
        partial = {"loss_sum": 0.0, "correct": 0, "seen": 0, "time": 0.0, "lr": None}
        empty = dict(partial)
        if done == E:
            break
        write_status(run_dir, "RUNNING", done, E, wall_time_s=wall())
        if stop_flag():
            return pause(done, 0, empty, "signal")
        if guard is not None and guard.should_pause(row["epoch_time_s"]):
            return pause(done, 0, empty, "time_guard")
        if done % s.ckpt_every == 0 or done in sinfo.milestones:
            save_ckpt(done, 0, empty)

    return _finish(model, s, run_dir, history, wall(), log)


def _finish(model: nn.Module, s: TrainSettings, run_dir: Path, history: List[dict], wall_s: float, log) -> dict:
    final_acc = history[-1]["test_acc"]
    m = copy.deepcopy(model).cpu().float().to(memory_format=torch.contiguous_format).eval()
    remove_masks(m)
    sd = m.state_dict()
    cfg = cfg_from_model(m) if hasattr(m, "features") else None
    atomic_torch_save({"state_dict": sd, "cfg": cfg, "run_id": s.run_id, "arch_ref": "arch.json" if cfg else None},
                      run_dir / "final.pt")
    rep = model_report(m)
    metrics = {"run_id": s.run_id, "acc_fp32": final_acc, "epochs": s.epochs, **rep,
               "weight_sparsity": weight_sparsity(m), "wall_time_s": round(wall_s, 1), "finished": now_iso()}
    atomic_write_json(run_dir / "metrics.json", metrics)
    write_status(run_dir, "DONE", s.epochs, s.epochs, wall_time_s=round(wall_s, 1), acc_fp32=final_acc)
    atomic_write_bytes(run_dir / "DONE", b"")
    try:
        os.remove(run_dir / "last.pt")
    except FileNotFoundError:
        pass
    log(f"[{s.run_id}] DONE acc={final_acc:.2f}% epochs={s.epochs} wall={wall_s / 60:.1f} min")
    return {"status": "DONE", "epochs_done": s.epochs, "acc_fp32": final_acc}
