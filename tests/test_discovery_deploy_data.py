"""Input discovery, FX quantization + latency; plus the GPU-style data pipeline."""
import json

import torch

from conftest import TINY_CFG
from prunelab import config as C
from prunelab.discovery import discover_inputs
from prunelab.latency import latency_sweep, measure_latency
from prunelab.measure import size_bytes
from prunelab.models import VGG
from prunelab.quantize import pick_engine, quantize_ptq_fx


# ---------------------------------------------------------------- 9. input discovery

def _run(root, rid, done=False, last=False, epochs=0):
    d = root / "runs" / rid
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "DONE" if done else "PAUSED", "epochs_done": epochs}))
    if done:
        (d / "DONE").write_text("")
        (d / "final.pt").write_text("x")
    if last:
        (d / "last.pt").write_text("x")


def test_input_discovery_nested(tmp_path):
    inp = tmp_path / "kaggle" / "input"
    j01 = inp / "notebooks" / "someuser" / "prunelab-j01-base" / "deeper"
    j01.mkdir(parents=True)
    (j01 / C.MARKER_NAME).write_text(json.dumps({"job_id": "J01"}))
    _run(j01, "c10_vgg16_s0_base", done=True, epochs=160)
    _run(j01, "c10_vgg16_s1_base", last=True, epochs=95)
    cell = j01 / "pruned" / "c10_vgg16_s0_st50"
    cell.mkdir(parents=True)
    (cell / "prune_info.json").write_text("{}")
    (j01 / "pruned" / "c10_vgg16_s0_st70").mkdir()      # incomplete cell (no prune_info.json): ignored

    j02 = inp / "prunelab-j02-struct"                      # second input: newer partial of s1 base
    j02.mkdir(parents=True)
    (j02 / C.MARKER_NAME).write_text(json.dumps({"job_id": "J02"}))
    _run(j02, "c10_vgg16_s1_base", last=True, epochs=120)

    smoke = inp / "prunelab-j00-smoke"                     # smoke outputs are never used as inputs
    smoke.mkdir()
    (smoke / C.MARKER_NAME).write_text(json.dumps({"job_id": "J00", "smoke": True}))
    _run(smoke, "c10_vgg16_s0_st30_ftsmall", done=True, epochs=2)

    idx = discover_inputs(inp)
    assert idx.done("c10_vgg16_s0_base")
    s1 = idx.runs["c10_vgg16_s1_base"]
    assert s1.status == "PARTIAL" and s1.epochs_done == 120 and s1.job_id == "J02"
    assert list(idx.cells) == ["c10_vgg16_s0_st50"]
    assert "c10_vgg16_s0_st30_ftsmall" not in idx.runs
    assert len(idx.skipped_smoke) == 1


def test_discovery_missing_root(tmp_path):
    assert discover_inputs(tmp_path / "nope").runs == {}
    assert discover_inputs(None).runs == {}


# ---------------------------------------------------------------- 10. quantization + latency

def test_fx_quantization_and_latency(tiny_data):
    torch.manual_seed(0)
    m = VGG(TINY_CFG).eval()
    q, engine = quantize_ptq_fx(m, tiny_data.calib_batches(2, 16))
    assert engine in torch.backends.quantized.supported_engines and engine == pick_engine()
    x = next(tiny_data.test_batches(8))[0].contiguous()
    out32, out8 = m(x), q(x)
    assert out8.shape == out32.shape and torch.isfinite(out8).all()
    raw32, gz32 = size_bytes(m.state_dict())
    raw8, gz8 = size_bytes(q.state_dict())
    assert raw8 < raw32 and gz32 <= raw32
    lat = measure_latency(q, threads=1, warmup=3, iters=10)
    assert 0 < lat["median_ms"] <= lat["p90_ms"] < 1000
    rows = latency_sweep({"a": lambda: m, "b": lambda: q}, threads=1, passes=2, warmup=1, iters=3)
    assert len(rows) == 4 and {r["pass"] for r in rows} == {0, 1}


def test_quantized_size_shrinks_for_vgg16():
    m = VGG().eval()
    calib = [torch.randn(4, 3, 32, 32)]
    q, _ = quantize_ptq_fx(m, calib)
    raw32, _ = size_bytes(m.state_dict())
    raw8, _ = size_bytes(q.state_dict())
    assert raw8 < 0.35 * raw32


# ---------------------------------------------------------------- data pipeline

def test_augment_crop_flip(tiny_data):
    x = tiny_data.train_x[:4]
    four = torch.full((4,), 4)
    no = torch.zeros(4, dtype=torch.bool)
    assert torch.equal(tiny_data.augment(x, four, four, no), x)                     # centre crop = identity
    assert torch.equal(tiny_data.augment(x, four, four, ~no), x.flip(3))
    shifted = tiny_data.augment(x, torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long), no)
    assert torch.all(shifted[:, :, :4, :] == 0) and torch.equal(shifted[:, :, 4:, 4:], x[:, :, :28, :28])


def test_epoch_plan_seeded(tiny_data):
    a = tiny_data.epoch_plan(0, 3)
    b = tiny_data.epoch_plan(0, 3)
    c = tiny_data.epoch_plan(0, 4)
    d = tiny_data.epoch_plan(1, 3)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    assert not torch.equal(a[0], c[0]) and not torch.equal(a[0], d[0])
    assert sorted(a[0].tolist()) == list(range(tiny_data.n_train))


def test_normalization_and_batches(tiny_data):
    batches = list(tiny_data.train_batches(0, 0, 16))
    assert len(batches) == 4 and batches[-1][1].shape == (16, 3, 32, 32)
    x = batches[0][1]
    assert x.dtype == torch.float32 and x.is_contiguous(memory_format=torch.channels_last)
    full = tiny_data.normalize(torch.full((1, 3, 32, 32), 255, dtype=torch.uint8))
    exp = (1 - torch.tensor(C.CIFAR10_MEAN)) / torch.tensor(C.CIFAR10_STD)
    assert torch.allclose(full[0, :, 0, 0], exp)


def test_discovery_excludes_own_output(tmp_path):
    """On Colab the job's own output folder sits inside the inputs root; it must not be an input."""
    root = tmp_path / "prunelab_runs"
    for slug, job in [("prunelab-j01-base", "J01"), ("prunelab-colab-j02-struct", "J02")]:
        d = root / slug
        d.mkdir(parents=True)
        (d / C.MARKER_NAME).write_text(json.dumps({"job_id": job}))
    _run(root / "prunelab-j01-base", "c10_vgg16_s0_base", done=True, epochs=160)
    _run(root / "prunelab-colab-j02-struct", "c10_vgg16_s0_st50_ftsmall", last=True, epochs=10)
    idx = discover_inputs(root, exclude=root / "prunelab-colab-j02-struct")
    assert idx.done("c10_vgg16_s0_base")
    assert "c10_vgg16_s0_st50_ftsmall" not in idx.runs
    assert [m["job_id"] for m in idx.markers] == ["J01"]


def test_runner_input_trust_rules(tmp_path):
    """Smoke jobs never use (or provide) real inputs; --tiny-test keeps real input semantics for non-smoke jobs."""
    from prunelab.runner import Runner
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "JS.json").write_text(json.dumps({"job_id": "JS", "slug": "s", "smoke": {"n_train": 10, "epochs": 1},
                                              "runs": []}))
    (jobs / "JR.json").write_text(json.dumps({"job_id": "JR", "slug": "r", "smoke": None, "runs": []}))
    mk = lambda job, **kw: Runner(job, tmp_path / "out", None, local=True, jobs_dir=jobs, **kw)
    assert mk("JR").trust_inputs                                   # real job
    assert not mk("JR", smoke=True).trust_inputs                   # local smoke of a real job
    assert mk("JR", smoke=True, tiny_test=True).trust_inputs       # tiny test of a real job
    assert not mk("JS").trust_inputs                               # smoke manifest (J00)
    assert not mk("JS", smoke=True, tiny_test=True).trust_inputs   # ... even with --tiny-test


def test_colab_baseline_sanity_gate():
    from prunelab.colab import baseline_problems
    ok = {"runs": {"c10_vgg16_s0_base": {"status": "DONE", "acc_fp32": 93.4},
                   "c10_vgg16_s0_st50_ftsmall": {"status": "DONE", "acc_fp32": 10.0}}}
    assert baseline_problems(ok) == []
    low = {"runs": {"c10_vgg16_s1_base": {"status": "DONE", "acc_fp32": 91.9}}}
    assert baseline_problems(low) == ["c10_vgg16_s1_base=91.9"]
    assert baseline_problems({"runs": {"c10_vgg16_s1_base": {"status": "PAUSED", "acc_fp32": None}}}) == []
