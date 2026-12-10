"""Resume equivalence, atomic writes, time guard (fake clock) and PAUSE."""
import os

import pytest
import torch

from conftest import TINY_CFG
from prunelab import checkpoint as ck
from prunelab.guard import TimeGuard
from prunelab.models import VGG
from prunelab.prune import apply_masks, compute_unstructured_masks
from prunelab.registry import RunSpec
from prunelab.runner import order_queue, pick_next
from prunelab.train import TrainSettings, train_run


def settings(cond="base", epochs=4, **kw):
    d = dict(run_id="t", condition=cond, epochs=epochs, seed=0, device="cpu", batch_size=16, eval_every=2,
             ckpt_every=2)
    d.update(kw)
    return TrainSettings(**d)


def final_params(run_dir):
    return ck.torch_load(run_dir / "final.pt")["state_dict"]


def assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


class StopAfter:
    """stop_flag that fires after n calls (i.e. after n training batches)."""

    def __init__(self, n):
        self.n, self.calls = n, 0

    def __call__(self):
        self.calls += 1
        return self.calls >= self.n


# ---------------------------------------------------------------- 6. resume equivalence

@pytest.mark.parametrize("cond", ["base", "ftlarge"])
def test_resume_epoch_boundary_bitwise(tmp_path, tiny_data, cond):
    straight = train_run(lambda: VGG(TINY_CFG), settings(cond), tiny_data, tmp_path / "a", log=lambda m: None)
    assert straight["status"] == "DONE"

    # 2 epochs, then a "crash" (pause via guard), then resume for the remaining 2
    class FakeGuard:
        def should_pause(self, _):
            return True

    r1 = train_run(lambda: VGG(TINY_CFG), settings(cond), tiny_data, tmp_path / "b", guard=FakeGuard(),
                   log=lambda m: None)
    assert r1 == {"status": "PAUSED", "epochs_done": 1}
    r2 = train_run(lambda: VGG(TINY_CFG), settings(cond), tiny_data, tmp_path / "b", guard=None, log=lambda m: None)
    assert r2["status"] == "DONE"
    assert_same(final_params(tmp_path / "a"), final_params(tmp_path / "b"))
    assert (tmp_path / "a" / "history.csv").read_text() .count("\n") == 5
    assert not (tmp_path / "b" / "last.pt").exists() and (tmp_path / "b" / "DONE").exists()


def test_resume_two_plus_two_from_periodic_checkpoint(tmp_path, tiny_data):
    """Train 4 straight vs. train, lose everything after the epoch-2 checkpoint, resume: identical."""
    train_run(lambda: VGG(TINY_CFG), settings(), tiny_data, tmp_path / "a", log=lambda m: None)
    run_b = tmp_path / "b"

    class GuardAt3:  # pause after epoch 3; then roll last.pt back to the epoch-2 checkpoint
        def should_pause(self, _):
            import csv
            rows = list(csv.DictReader(open(run_b / "history.csv")))
            return len(rows) == 3

    snap = {}
    orig = ck.atomic_torch_save

    def spy(obj, path):
        orig(obj, path)
        if str(path).endswith("last.pt") and obj["epoch"] == 2:
            snap["e2"] = open(path, "rb").read()

    import prunelab.train as T
    T.atomic_torch_save = spy
    try:
        train_run(lambda: VGG(TINY_CFG), settings(), tiny_data, run_b, guard=GuardAt3(), log=lambda m: None)
    finally:
        T.atomic_torch_save = orig
    (run_b / "last.pt").write_bytes(snap["e2"])  # simulate losing epoch 3
    r = train_run(lambda: VGG(TINY_CFG), settings(), tiny_data, run_b, log=lambda m: None)
    assert r["status"] == "DONE"
    assert_same(final_params(tmp_path / "a"), final_params(run_b))
    assert (run_b / "history.csv").read_text().count("\n") == 5  # header + 4 epochs, no duplicate rows


def test_resume_mid_epoch_after_signal_bitwise(tmp_path, tiny_data):
    train_run(lambda: VGG(TINY_CFG), settings("ftlarge"), tiny_data, tmp_path / "a", log=lambda m: None)
    r1 = train_run(lambda: VGG(TINY_CFG), settings("ftlarge"), tiny_data, tmp_path / "b", stop_flag=StopAfter(6),
                   log=lambda m: None)
    assert r1["status"] == "PAUSED"
    last = ck.torch_load(tmp_path / "b" / "last.pt")
    # 4 batches/epoch; the flag is checked after every batch and once at each epoch end:
    # calls 1-4 = epoch 0 batches, 5 = epoch-0 end, 6 = after epoch 1 batch 0 -> resume at (1, 1)
    assert last["epoch"] == 1 and last["batch"] == 1
    train_run(lambda: VGG(TINY_CFG), settings("ftlarge"), tiny_data, tmp_path / "b", log=lambda m: None)
    assert_same(final_params(tmp_path / "a"), final_params(tmp_path / "b"))
    ha = (tmp_path / "a" / "history.csv").read_text().splitlines()
    hb = (tmp_path / "b" / "history.csv").read_text().splitlines()
    strip = lambda rows: [",".join(r.split(",")[:5]) for r in rows]  # drop epoch_time_s
    assert strip(ha) == strip(hb)


def test_resume_unstructured_masked(tmp_path, tiny_data):
    masks = compute_unstructured_masks(VGG(TINY_CFG), 80)
    build = lambda: apply_masks(VGG(TINY_CFG), masks)

    class PauseOnce:
        def should_pause(self, _):
            return True

    train_run(build, settings("scrE"), tiny_data, tmp_path / "a", log=lambda m: None)
    train_run(build, settings("scrE"), tiny_data, tmp_path / "b", guard=PauseOnce(), log=lambda m: None)
    train_run(build, settings("scrE"), tiny_data, tmp_path / "b", log=lambda m: None)
    a, b = final_params(tmp_path / "a"), final_params(tmp_path / "b")
    assert_same(a, b)
    assert not any(k.endswith("_orig") or k.endswith("_mask") for k in a)  # prune.remove on export
    zeros = sum(int((v == 0).sum()) for k, v in a.items() if k.endswith("weight") and v.dim() > 1)
    total = sum(v.numel() for k, v in a.items() if k.endswith("weight") and v.dim() > 1)
    assert abs(zeros / total - 0.8) < 1e-3
    metrics = ck.read_json(tmp_path / "a" / "metrics.json")
    assert abs(metrics["weight_sparsity"] - 0.8) < 1e-3


def test_run_outputs(tmp_path, tiny_data):
    rd = tmp_path / "r"
    train_run(lambda: VGG(TINY_CFG), settings(epochs=3), tiny_data, rd, meta={"x": 1}, log=lambda m: None)
    names = {p.name for p in rd.iterdir()}
    assert names == {"meta.json", "history.csv", "status.json", "final.pt", "metrics.json", "DONE"}
    rows = (rd / "history.csv").read_text().splitlines()
    assert rows[0] == "epoch,lr,train_loss,train_acc,test_acc,epoch_time_s"
    assert rows[1].split(",")[4] == ""          # epoch 1: no eval (eval_every=2)
    assert rows[2].split(",")[4] != ""          # epoch 2: eval
    assert rows[3].split(",")[4] != ""          # final epoch: eval
    m = ck.read_json(rd / "metrics.json")
    assert m["acc_fp32"] == float(rows[3].split(",")[4])
    assert ck.read_json(rd / "status.json")["status"] == "DONE"
    # a DONE run is never retrained
    assert train_run(lambda: VGG(TINY_CFG), settings(epochs=3), tiny_data, rd, log=lambda m: None)["status"] == "DONE"


# ---------------------------------------------------------------- 7. atomic write

def test_atomic_save_survives_crash(tmp_path, monkeypatch):
    p = tmp_path / "last.pt"
    ck.atomic_torch_save({"epoch": 5, "w": torch.ones(3)}, p)

    real_save = torch.save

    def crashing_save(obj, f, *a, **k):
        f.write(b"partial garbage")
        raise RuntimeError("simulated crash mid-save")

    monkeypatch.setattr(torch, "save", crashing_save)
    with pytest.raises(RuntimeError):
        ck.atomic_torch_save({"epoch": 10, "w": torch.zeros(3)}, p)
    monkeypatch.setattr(torch, "save", real_save)
    loaded = ck.torch_load(p)
    assert loaded["epoch"] == 5 and torch.equal(loaded["w"], torch.ones(3))


def test_atomic_json(tmp_path):
    ck.atomic_write_json(tmp_path / "a.json", {"x": 1})
    assert ck.read_json(tmp_path / "a.json") == {"x": 1}
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


# ---------------------------------------------------------------- 8. time guard (fake clock)

class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def spec(rid, est, tier="A", kind="st", deps=("b",)):
    return RunSpec(rid, 0, kind, 50, "ftsmall", tier, list(deps), "c", 40, None, est)


def test_guard_can_start_and_pause():
    clk = Clock(0)
    g = TimeGuard(0, budget_s=11 * 3600, margin_s=20 * 60, clock=clk)
    assert g.can_start(10 * 3600)            # 10h + 20m <= 11h
    assert not g.can_start(10.75 * 3600)     # 10h45 + 20m > 11h
    clk.t = 10 * 3600
    assert g.can_start(30 * 60) and not g.can_start(45 * 60)
    assert not g.should_pause(60)            # 10h + 5m + 20m <= 11h
    clk.t = 10.6 * 3600
    assert g.should_pause(60)                # 10h36 + 5m + 20m > 11h
    clk.t = 10 * 3600
    assert g.should_pause(30 * 60)           # 1.5 x 30 min lookahead


def test_pick_next_respects_budget():
    clk = Clock(0)
    g = TimeGuard(0, budget_s=11 * 3600, margin_s=20 * 60, clock=clk)
    big, small = spec("big", 8 * 3600), spec("small", 1 * 3600)
    q = order_queue([small, big])
    assert [s.run_id for s in q] == ["big", "small"]      # longest first
    assert pick_next(q, lambda s: True, g).run_id == "big"
    clk.t = 5 * 3600                                       # big no longer fits, small does
    assert pick_next(q, lambda s: True, g).run_id == "small"
    clk.t = 9.8 * 3600                                     # nothing fits, 72 min left: start and let it PAUSE
    assert pick_next(q, lambda s: True, g).run_id == "big"
    clk.t = 10.4 * 3600                                    # too little time for meaningful progress
    assert pick_next(q, lambda s: True, g) is None
    clk.t = 0
    assert pick_next(q, lambda s: False, g) is None        # dependencies not met


def test_order_queue_tiers_and_dependencies():
    base = spec("base", 1, kind="base", deps=())
    q = order_queue([spec("c", 9e9, tier="C"), spec("a1", 10), base, spec("b1", 99, tier="B")])
    assert [s.run_id for s in q] == ["base", "a1", "b1", "c"]


def test_running_run_pauses_with_fake_clock(tmp_path, tiny_data):
    clk = Clock(0)
    g = TimeGuard(0, budget_s=3600, margin_s=600, clock=clk)

    def builder():
        return VGG(TINY_CFG)

    class TickingData:  # advance the fake clock 10 minutes per epoch
        def __getattr__(self, k):
            return getattr(tiny_data, k)

        def train_batches(self, *a, **k):
            clk.t += 600
            return tiny_data.train_batches(*a, **k)

    r = train_run(builder, settings(epochs=10), TickingData(), tmp_path / "r", guard=g, log=lambda m: None)
    # after epoch e: elapsed = 600e; pause when 600e + 300 + 600 > 3600 -> e >= 5 (5*600+900=3900)
    assert r == {"status": "PAUSED", "epochs_done": 5}
    st = ck.read_json(tmp_path / "r" / "status.json")
    assert st["status"] == "PAUSED" and st["reason"] == "time_guard"
    assert ck.torch_load(tmp_path / "r" / "last.pt")["epoch"] == 5
