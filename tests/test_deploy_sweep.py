"""C01 deployment sweep (deploy_sweep.run_deploy) end to end on tiny models and synthetic data."""
import csv
import json

import torch

from conftest import TINY_CFG
from prunelab import config as C
from prunelab.deploy_sweep import run_deploy, sha256
from prunelab.models import VGG


def _done_run(job_root, rid, seed, acc=90.0):
    d = job_root / "runs" / rid
    d.mkdir(parents=True)
    torch.manual_seed(seed)
    m = VGG(TINY_CFG)
    torch.save({"state_dict": m.state_dict(), "cfg": TINY_CFG, "run_id": rid}, d / "final.pt")
    (d / "metrics.json").write_text(json.dumps({"acc_fp32": acc}))
    (d / "DONE").write_text("")
    return d


def _inputs(tmp_path, smoke=False):
    root = tmp_path / "in" / "prunelab-colab-j02-struct"
    root.mkdir(parents=True)
    (root / C.MARKER_NAME).write_text(json.dumps({"job_id": "J02", "smoke": smoke}))
    a = _done_run(root, "c10_vgg16_s0_st50_ftsmall", 0)
    b = _done_run(root, "c10_vgg16_s0_st50_scrE", 1)
    return tmp_path / "in", a, b


MANIFEST = {"job_id": "C01", "slug": "prunelab-c01-deploy", "mode": "deploy",
            "runs": ["c10_vgg16_s0_st50_ftsmall", "c10_vgg16_s0_st50_scrE", "c10_vgg16_s0_st70_scrE"],
            "deploy": {"threads": 1, "warmup": 1, "iters": 3, "passes": 2, "calib_batches": 2,
                       "max_eval_images": 64}}


def test_deploy_sweep_rows_and_passes(tmp_path):
    inputs, a, b = _inputs(tmp_path)
    out = tmp_path / "out"
    assert run_deploy(MANIFEST, out, inputs, fake_data=True, local=True) == 0
    rows = list(csv.DictReader(open(out / "deploy.csv")))
    assert len(rows) == 4  # 2 models x 2 passes
    assert {(r["run_id"], r["pass"]) for r in rows} == {(rid, p) for rid in (a.name, b.name) for p in ("0", "1")}
    for r in rows:
        assert float(r["lat_fp32_med"]) > 0 and float(r["lat_int8_med"]) > 0
        assert int(r["size_int8"]) < int(r["size_fp32"]) and r["threads"] == "1"
        assert abs(float(r["int8_drop"]) - (float(r["acc_fp32_cpu"]) - float(r["acc_int8"]))) < 1e-3
    lat = list(csv.DictReader(open(out / "latency_raw.csv")))
    assert len(lat) == 8  # 2 models x 2 precisions x 2 passes
    for p in ("0", "1"):  # every pass measures every (model, precision) exactly once
        assert sorted((r["run_id"], r["precision"]) for r in lat if r["pass"] == p) == sorted(
            (rid, pr) for rid in (a.name, b.name) for pr in ("fp32", "int8"))
    s = json.loads((out / "job_summary.json").read_text())
    assert s["n_models"] == 2 and s["missing"] == ["c10_vgg16_s0_st70_scrE"] and s["latency_passes_complete"] == 2
    assert not s["complete"] and (out / "DEPLOY_INCOMPLETE").exists()  # a requested model was missing
    assert json.loads((out / C.MARKER_NAME).read_text())["mode"] == "deploy"


def test_deploy_sweep_checks_hash_and_ignores_smoke(tmp_path):
    inputs, a, b = _inputs(tmp_path)
    (inputs / "models_index.json").write_text(json.dumps({"runs": {
        a.name: {"sha256": sha256(a / "final.pt")}, b.name: {"sha256": "0" * 64}}}))
    smoke_root = inputs / "prunelab-colab-j00-smoke"
    smoke_root.mkdir()
    (smoke_root / C.MARKER_NAME).write_text(json.dumps({"job_id": "J00", "smoke": True}))
    _done_run(smoke_root, "c10_vgg16_s0_st70_scrE", 2)
    out = tmp_path / "out"
    m = dict(MANIFEST, runs=[])  # empty list -> every DONE run in the inputs
    run_deploy(m, out, inputs, fake_data=True, local=True)
    s = json.loads((out / "job_summary.json").read_text())
    assert s["bad_hash"] == [b.name] and s["n_models"] == 1  # corrupted model refused, smoke model ignored
    rows = list(csv.DictReader(open(out / "deploy.csv")))
    assert {r["run_id"] for r in rows} == {a.name}


def test_models_index_merged_from_two_datasets(tmp_path):
    """C02 reads two models datasets; their models_index.json files are merged, conflicts are refused."""
    import json as _json
    from prunelab.deploy_sweep import find_models_index
    a, b = tmp_path / "prunelab-models", tmp_path / "prunelab-models-extra"
    a.mkdir()
    b.mkdir()
    (a / "models_index.json").write_text(_json.dumps({"runs": {"r1": {"sha256": "x"}}}))
    (b / "models_index.json").write_text(_json.dumps({"runs": {"r2": {"sha256": "y"}}}))
    assert set(find_models_index(tmp_path)["runs"]) == {"r1", "r2"}
    (b / "models_index.json").write_text(_json.dumps({"runs": {"r1": {"sha256": "z"}}}))
    import pytest as _pytest
    with _pytest.raises(RuntimeError):
        find_models_index(tmp_path)
