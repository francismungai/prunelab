"""Job runner: input discovery, queue, one worker subprocess per GPU, time guard, summary.

Kaggle:  called from kaggle/entry.py  ->  main(["--job", "J02"])
Local:   python -m prunelab.runner --job J00 --local --smoke     (CPU, 200 images, 1 epoch per run)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import config as C
from .checkpoint import append_jsonl, atomic_write_json, read_json, torch_load
from .discovery import InputIndex, discover_inputs
from .guard import TimeGuard
from .registry import RunSpec, base_id, get_run, load_timing, with_smoke
from .train import now_iso
from .version import PKG_ROOT, get_code_version

SRC_ROOT = PKG_ROOT.parent
JOBS_DIR_CANDIDATES = [PKG_ROOT.parents[1] / "jobs", PKG_ROOT.parent / "jobs"]


# ================================================================ pure helpers (unit-tested)

def order_queue(specs: List[RunSpec]) -> List[RunSpec]:
    """Tier, then dependencies (baselines first), then longest expected duration first."""
    return sorted(specs, key=lambda s: (s.tier, 0 if s.kind == "base" else 1, -s.est_seconds, s.run_id))


def pick_next(pending: List[RunSpec], is_runnable: Callable[[RunSpec], bool], guard: TimeGuard
              ) -> Optional[RunSpec]:
    """First runnable run that fits the time budget; if none fits but meaningful progress is possible,
    the first runnable one (it will PAUSE); otherwise None."""
    runnable = [s for s in pending if is_runnable(s)]
    for s in runnable:
        if guard.can_start(s.est_seconds):
            return s
    if runnable and guard.can_make_progress():
        return runnable[0]
    return None


def working_usage(root: Path) -> tuple[int, int]:
    n = size = 0
    for dirpath, _, files in os.walk(root):
        for f in files:
            n += 1
            try:
                size += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return n, size


def budget_allows_new_run(root: Path) -> tuple[bool, str]:
    n, size = working_usage(root)
    if n + C.FILES_PER_RUN_EST > C.MAX_WORKING_FILES:
        return False, f"file budget: {n} files"
    if size + C.BYTES_PER_RUN_EST > C.MAX_WORKING_BYTES:
        return False, f"size budget: {size / 1e9:.2f} GB"
    return True, ""


def find_jobs_dir() -> Path:
    for d in JOBS_DIR_CANDIDATES:
        if d.is_dir():
            return d
    raise FileNotFoundError("jobs/ directory not found")


def load_manifest(job_id: str, jobs_dir: Optional[Path] = None) -> dict:
    jobs_dir = jobs_dir or find_jobs_dir()
    return json.loads((jobs_dir / f"{job_id}.json").read_text(encoding="utf-8"))


# ================================================================ runner

@dataclass
class Slot:
    index: int
    device: str
    cuda_visible: Optional[str]
    proc: Optional[subprocess.Popen] = None
    run_id: Optional[str] = None
    started: float = 0.0


@dataclass
class RunState:
    spec: RunSpec
    status: str = "PENDING"        # PENDING RUNNING DONE PAUSED FAILED DONE_IN_INPUT BLOCKED
    note: str = ""
    gpu: Optional[int] = None
    session_s: float = 0.0
    extra: dict = field(default_factory=dict)


class Runner:
    def __init__(self, job_id: str, out: Path, inputs_root: Optional[Path], local: bool = False,
                 smoke: bool = False, fake_data: bool = False, data_dir: Optional[Path] = None,
                 job_start: Optional[float] = None, budget_s: float = C.JOB_TIME_BUDGET_H * 3600,
                 poll_s: float = 5.0, n_slots: Optional[int] = None, jobs_dir: Optional[Path] = None,
                 tiny_test: bool = False):
        self.job_id = job_id
        self.out = Path(out)
        self.inputs_root = inputs_root
        self.local = local
        self.fake_data = fake_data
        self.data_dir = Path(data_dir) if data_dir else C.default_data_dir()
        self.job_start = job_start or time.time()
        self.guard = TimeGuard(self.job_start, budget_s)
        self.poll_s = poll_s
        self.manifest = load_manifest(job_id, jobs_dir)
        sm = dict(self.manifest.get("smoke") or {})
        if smoke:  # local smoke: tiny everything
            sm.update({"n_train": 200, "n_test": 200, "epochs": 1})
        self.smoke = sm or None
        # Smoke outputs must never be used as (or use) real inputs. --tiny-test (local tests only) uses tiny
        # data/epochs but keeps real input semantics so the J01 -> J02 hand-over can be tested end to end.
        self.manifest_smoke = bool(self.manifest.get("smoke"))
        self.trust_inputs = (not self.smoke) or (tiny_test and not self.manifest_smoke)
        self.n_slots_override = n_slots
        self.states: Dict[str, RunState] = {}
        self.index = InputIndex()
        self.stopping = False
        self.code_version = get_code_version()
        self.log_path = self.out / "job_log.jsonl"

    # ------------------------------------------------------------ setup
    def log(self, msg: str) -> None:
        print(f"[runner {time.strftime('%H:%M:%S')} +{self.guard.elapsed() / 60:.1f}m] {msg}", flush=True)

    def event(self, **kw) -> None:
        append_jsonl(self.log_path, {"t": now_iso(), **kw})

    def make_slots(self) -> List[Slot]:
        n_gpu = 0
        if not self.local:
            import torch
            n_gpu = torch.cuda.device_count()
        if self.n_slots_override:
            n_gpu = min(n_gpu, self.n_slots_override) if n_gpu else 0
        if n_gpu == 0:
            return [Slot(0, "cpu", None)]
        return [Slot(i, "cuda", str(i)) for i in range(n_gpu)]

    def build_states(self) -> None:
        timing = load_timing(self.out / "timing.json") or self.index_timing() or load_timing()
        for rid in self.manifest["runs"]:
            spec = get_run(rid, timing)
            if self.smoke:
                spec = with_smoke(spec, int(self.smoke["epochs"]))
                spec.est_seconds = 60.0
            st = RunState(spec)
            local_dir = self.out / "runs" / rid
            if (local_dir / "DONE").is_file():
                st.status, st.note = "DONE", "already DONE in this job's output"
            elif self.trust_inputs and self.index.done(rid):
                st.status, st.note = "DONE_IN_INPUT", str(self.index.runs[rid].path)
            self.states[rid] = st

    def index_timing(self) -> Optional[dict]:
        for m in self.index.markers:
            t = load_timing(Path(m["_root"]) / "timing.json")
            if t:
                return t
        return None

    # ------------------------------------------------------------ dependencies and cells
    def base_final(self, seed: int) -> Optional[Path]:
        rid = base_id(seed)
        p = self.out / "runs" / rid
        if (p / "DONE").is_file():
            return p / "final.pt"
        if self.trust_inputs and self.index.done(rid):
            return self.index.runs[rid].path / "final.pt"
        return None

    def dep_done(self, rid: str) -> bool:
        if (self.out / "runs" / rid / "DONE").is_file():
            return True
        return self.trust_inputs and self.index.done(rid)

    def dep_failed(self, spec: RunSpec) -> bool:
        return any(self.states.get(d) and self.states[d].status in ("FAILED", "BLOCKED") for d in spec.deps)

    def is_runnable(self, spec: RunSpec) -> bool:
        return all(self.dep_done(d) for d in spec.deps)

    def cell_dir(self, spec: RunSpec) -> Optional[Path]:
        if spec.cell_id is None:
            return None
        if self.trust_inputs and spec.cell_id in self.index.cells:
            return self.index.cells[spec.cell_id]
        local = self.out / "pruned" / spec.cell_id
        from .prune import cell_complete, make_pruned_cell
        if cell_complete(local):
            return local
        bf = self.base_final(spec.seed)
        if bf is None:
            return None
        self.log(f"pruning cell {spec.cell_id} from {bf}")
        t0 = time.time()
        info = make_pruned_cell(torch_load(bf)["state_dict"], spec.kind, spec.ratio, local, spec.cell_id,
                                base_id(spec.seed))
        self.event(event="pruned", cell_id=spec.cell_id, seconds=round(time.time() - t0, 1),
                   macs_effective=info["macs_effective"], scrB_epochs=info["scrB_epochs"],
                   scrB_epochs_uncapped=info["scrB_epochs_uncapped"])
        return local

    # ------------------------------------------------------------ workers
    def launch(self, slot: Slot, spec: RunSpec) -> None:
        cell = self.cell_dir(spec)
        args = [sys.executable, "-m", "prunelab.worker", "--run-id", spec.run_id, "--out", str(self.out),
                "--device", slot.device, "--gpu-index", str(slot.index), "--job-id", self.job_id,
                "--job-start", str(self.job_start), "--budget-s", str(self.guard.budget_s),
                "--data-dir", str(self.data_dir)]
        if cell is not None:
            args += ["--cell-dir", str(cell)]
        rec = self.index.runs.get(spec.run_id)
        if (self.trust_inputs and rec is not None and rec.status == "PARTIAL"
                and not (self.out / "runs" / spec.run_id / "last.pt").exists()):
            args += ["--resume-from", str(rec.path / "last.pt")]
            self.log(f"{spec.run_id}: resuming from input {rec.path} (epoch {rec.epochs_done})")
        if self.smoke:
            args += ["--smoke-epochs", str(self.smoke["epochs"]), "--n-train", str(self.smoke.get("n_train") or 0),
                     "--n-test", str(self.smoke.get("n_test") or 0)]
        if self.fake_data:
            args += ["--fake-data"]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        if slot.cuda_visible is not None:
            env["CUDA_VISIBLE_DEVICES"] = slot.cuda_visible
        env["PRUNELAB_CODE_VERSION"] = self.code_version
        slot.proc = subprocess.Popen(args, env=env)
        slot.run_id, slot.started = spec.run_id, time.time()
        st = self.states[spec.run_id]
        st.status, st.gpu = "RUNNING", slot.index
        self.log(f"start {spec.run_id} on {slot.device}:{slot.index} (est {spec.est_seconds / 60:.0f} min, "
                 f"{spec.epochs} ep)")

    def reap(self, slot: Slot) -> None:
        rc = slot.proc.wait()
        rid = slot.run_id
        st = self.states[rid]
        st.session_s += time.time() - slot.started
        status = (read_json(self.out / "runs" / rid / "status.json", {}) or {})
        s = status.get("status", "UNKNOWN")
        if s in ("DONE", "PAUSED", "FAILED"):
            st.status = s
        else:
            st.status = "FAILED"
            st.note = f"worker exited rc={rc} with status {s}"
            from .checkpoint import atomic_write_text
            atomic_write_text(self.out / "runs" / rid / "error.txt", f"worker process exited with code {rc}\n")
            from .train import write_status
            write_status(self.out / "runs" / rid, "FAILED", int(status.get("epochs_done", 0) or 0),
                         st.spec.epochs, run_id=rid, error=st.note)
        if s == "FAILED":
            st.note = status.get("error", "")
        st.extra = status
        self.log(f"end {rid}: {st.status} (rc={rc}, {st.session_s / 60:.1f} min) {st.note}")
        slot.proc, slot.run_id = None, None

    # ------------------------------------------------------------ main loop
    def run(self) -> dict:
        self.out.mkdir(parents=True, exist_ok=True)
        self.index = discover_inputs(self.inputs_root, exclude=self.out)
        atomic_write_json(self.out / C.MARKER_NAME, {"job_id": self.job_id, "slug": self.manifest.get("slug"),
                                                     "code_version": self.code_version, "start_time": now_iso(),
                                                     "smoke": not self.trust_inputs or self.manifest_smoke,
                                                     "tiny_test": bool(self.smoke) and self.trust_inputs, "local": self.local,
                                                     "platform": os.environ.get("PRUNELAB_PLATFORM", "local" if self.local else "kaggle")})
        self.event(event="job_start", job_id=self.job_id, code_version=self.code_version,
                   inputs=self.index.summary())
        self.log(f"job {self.job_id} code {self.code_version} smoke={self.smoke} inputs={self.index.summary()}")
        if not self.fake_data:
            from .data import ensure_downloaded
            ensure_downloaded(self.data_dir)
        extras = self.manifest.get("extras", [])
        if "timing" in extras:
            self.run_timing()
        self.build_states()
        queue = order_queue([s.spec for s in self.states.values() if s.status == "PENDING"])
        slots = self.make_slots()
        self.log(f"{len(queue)} runs queued on {len(slots)} slot(s): {[s.device + ':' + str(s.index) for s in slots]}")
        prev_handler = signal.signal(signal.SIGTERM, self._on_sigterm)
        try:
            self._loop(queue, slots)
        finally:
            signal.signal(signal.SIGTERM, prev_handler)
        if "deploy_check" in extras:
            self.run_deploy_check()
        return self.write_summary()

    def _on_sigterm(self, *_):
        self.stopping = True
        self.log("SIGTERM: forwarding to workers, no new runs")

    def _loop(self, queue: List[RunSpec], slots: List[Slot]) -> None:
        pending = list(queue)
        while True:
            for slot in slots:
                if slot.proc is not None and slot.proc.poll() is not None:
                    self.reap(slot)
            if self.stopping:
                for slot in slots:
                    if slot.proc is not None and slot.proc.poll() is None:
                        slot.proc.send_signal(signal.SIGTERM)
                for slot in slots:
                    if slot.proc is not None:
                        try:
                            slot.proc.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            slot.proc.kill()
                        self.reap(slot)
                break
            for s in list(pending):  # runs whose baseline failed can never start in this job
                if self.dep_failed(s):
                    self.states[s.run_id].status, self.states[s.run_id].note = "BLOCKED", "dependency failed"
                    pending.remove(s)
            for slot in slots:
                if slot.proc is not None or not pending:
                    continue
                ok, why = budget_allows_new_run(self.out)
                if not ok:
                    self.log(f"not starting new runs: {why}")
                    pending.clear()
                    break
                spec = pick_next(pending, self.is_runnable, self.guard)
                if spec is None:
                    continue
                pending.remove(spec)
                try:
                    self.launch(slot, spec)
                except Exception as e:  # noqa: BLE001 - e.g. pruning failure; keep the job alive
                    tb = traceback.format_exc()
                    self.states[spec.run_id].status, self.states[spec.run_id].note = "FAILED", f"launch: {e!r}"[:300]
                    d = self.out / "runs" / spec.run_id
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "error.txt").write_text(tb, encoding="utf-8")
                    self.log(f"launch failed for {spec.run_id}: {e!r}")
            busy = any(s.proc is not None for s in slots)
            if not busy:
                runnable_left = [s for s in pending if self.is_runnable(s)]
                if not runnable_left or pick_next(pending, self.is_runnable, self.guard) is None:
                    break
            time.sleep(self.poll_s)

    # ------------------------------------------------------------ extras
    def run_timing(self) -> None:
        dev = "cpu" if self.local else "cuda"
        args = [sys.executable, "-m", "prunelab.extras", "timing", "--out", str(self.out), "--device", dev,
                "--job-id", self.job_id]
        if self.local:
            args += ["--steps", "2", "--warmup", "1", "--n-train", "512", "--n-test", "256"]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        if not self.local:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        self.log("timing benchmark ...")
        rc = subprocess.run(args, env=env).returncode
        self.event(event="timing", rc=rc)

    def run_deploy_check(self) -> None:
        from .data import CIFAR10Device
        from .extras import run_deploy_check
        done = [rid for rid, st in self.states.items() if st.status == "DONE"]
        picks = [r for r in done if r.endswith("_base")][:1] + [r for r in done if "_st" in r][:1] + \
                [r for r in done if "_un" in r][:1]
        try:
            if self.fake_data:
                data = CIFAR10Device.synthetic(256, 256, device="cpu")
            else:
                data = CIFAR10Device.from_torchvision(self.data_dir, device="cpu", download=False, n_test=1000)
            run_deploy_check(self.out, data, picks, iters=20 if self.local else 50,
                             max_eval_images=200 if self.local else 1000)
        except Exception as e:  # noqa: BLE001
            self.log(f"deploy_check failed: {e!r}")
            atomic_write_json(self.out / "deploy_check.json", {"error": traceback.format_exc()})

    # ------------------------------------------------------------ summary
    def write_summary(self) -> dict:
        counts: Dict[str, int] = {}
        runs = {}
        for rid, st in self.states.items():
            counts[st.status] = counts.get(st.status, 0) + 1
            stj = read_json(self.out / "runs" / rid / "status.json", {}) or {}
            runs[rid] = {"status": st.status, "tier": st.spec.tier, "epochs_done": stj.get("epochs_done"),
                         "epochs_total": stj.get("epochs_total", st.spec.epochs), "gpu": st.gpu,
                         "session_s": round(st.session_s, 1), "wall_time_s": stj.get("wall_time_s"),
                         "acc_fp32": stj.get("acc_fp32"), "note": st.note}
        n, size = working_usage(self.out)
        summ = {"job_id": self.job_id, "slug": self.manifest.get("slug"), "code_version": self.code_version,
                "start_time": self.job_start, "end": now_iso(), "wall_h": round(self.guard.elapsed() / 3600, 3),
                "smoke": bool(self.smoke), "counts": counts, "runs": runs,
                "working_files": n, "working_bytes": size}
        atomic_write_json(self.out / "job_summary.json", summ)
        self.event(event="job_end", counts=counts, wall_h=summ["wall_h"])
        print("\n==== job summary: " + self.job_id + " ====", flush=True)
        print(f"{'run_id':40s} {'status':14s} {'epochs':>9s} {'acc':>7s} {'min':>7s}")
        for rid, r in runs.items():
            ep = f"{r['epochs_done'] or 0}/{r['epochs_total']}"
            acc = f"{r['acc_fp32']:.2f}" if isinstance(r["acc_fp32"], (int, float)) else "-"
            print(f"{rid:40s} {r['status']:14s} {ep:>9s} {acc:>7s} {r['session_s'] / 60:7.1f}")
        print(f"counts={counts} wall_h={summ['wall_h']} files={n} size={size / 1e9:.2f}GB", flush=True)
        return summ


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", required=True)
    p.add_argument("--local", action="store_true", help="run on this machine's CPU, write to ./_local_smoke/")
    p.add_argument("--smoke", action="store_true", help="tiny data (200 images) and 1 epoch per run")
    p.add_argument("--out", default=None)
    p.add_argument("--inputs", default=None)
    p.add_argument("--fake-data", action="store_true", help="synthetic data instead of CIFAR-10")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--job-start", type=float, default=None)
    p.add_argument("--budget-h", type=float, default=C.JOB_TIME_BUDGET_H)
    p.add_argument("--tiny-test", action="store_true", help="with --smoke: tiny runs that still use inputs (tests)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.local:
        out = Path(a.out or "_local_smoke")
        inputs = Path(a.inputs) if a.inputs else None
        poll = 0.5
    else:
        out = Path(a.out or "/kaggle/working")
        inputs = Path(a.inputs or "/kaggle/input")
        poll = 5.0
    manifest = load_manifest(a.job)
    if manifest.get("mode") == "deploy":  # C01: CPU deployment sweep instead of training
        from .deploy_sweep import run_deploy
        try:
            return run_deploy(manifest, out, inputs, data_dir=Path(a.data_dir) if a.data_dir else None,
                              job_start=a.job_start, budget_s=a.budget_h * 3600, fake_data=a.fake_data,
                              local=a.local)
        except Exception:  # noqa: BLE001 - the kernel must always exit 0 so outputs are saved
            traceback.print_exc()
            return 0 if not a.local else 1
    r = Runner(a.job, out, inputs, local=a.local, smoke=a.smoke, fake_data=a.fake_data, data_dir=a.data_dir,
               job_start=a.job_start, budget_s=a.budget_h * 3600, poll_s=poll, tiny_test=a.tiny_test)
    try:
        r.run()
    except Exception:  # noqa: BLE001 - the kernel must always exit 0 so outputs are saved
        traceback.print_exc()
        try:
            r.write_summary()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        return 0 if not a.local else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
