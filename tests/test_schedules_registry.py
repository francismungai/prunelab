"""Scratch-B epoch formula and LR schedules; plus registry sanity."""
import pytest
import torch

from prunelab import config as C
from prunelab.registry import build_registry, parse_run_id
from prunelab.schedules import build_scheduler, initial_lr, scratch_b_epochs


# ---------------------------------------------------------------- 4. Scratch-B

@pytest.mark.parametrize("ratio,expected", [(1.0, 160), (1.5, 240), (2.0, 320), (2.05, 320), (10.0, 320),
                                            (1.9, 304), (1.003125, 161)])
def test_scratch_b_epochs(ratio, expected):
    capped, uncapped = scratch_b_epochs(ratio * 1000.0, 1000.0)
    assert capped == expected
    assert uncapped == int(160 * ratio + 0.5)
    assert capped == min(uncapped, 320)


def test_scratch_b_rounds_half_up():
    assert scratch_b_epochs(160.5, 160.0) == (161, 161)  # 160.5 -> 161 (banker's rounding would give 160)


# ---------------------------------------------------------------- 5. schedules

def lrs_per_epoch(cond, epochs, steps=10):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=initial_lr(cond), momentum=0.9)
    sched, info = build_scheduler(opt, cond, epochs, steps)
    start, all_steps = [], []
    for _ in range(epochs):
        start.append(opt.param_groups[0]["lr"])
        for _ in range(steps):
            all_steps.append(opt.param_groups[0]["lr"])
            opt.step()
            if info.per_batch:
                sched.step()
        if not info.per_batch:
            sched.step()
    return start, all_steps, info, opt


def test_base_schedule():
    s, _, info, _ = lrs_per_epoch("base", 160)
    assert info.milestones == [80, 120]
    assert s[0] == pytest.approx(0.1) and s[79] == pytest.approx(0.1)
    assert s[80] == pytest.approx(0.01) and s[119] == pytest.approx(0.01)
    assert s[120] == pytest.approx(0.001) and s[159] == pytest.approx(0.001)


def test_ftsmall_constant():
    s, _, _, _ = lrs_per_epoch("ftsmall", 40)
    assert all(v == pytest.approx(0.001) for v in s)


def test_ftlarge_one_cycle():
    _, steps, info, opt = lrs_per_epoch("ftlarge", 40, steps=10)
    assert info.per_batch
    assert steps[0] == pytest.approx(0.1 / 25)
    peak = max(range(len(steps)), key=lambda i: steps[i])
    assert steps[peak] == pytest.approx(0.1, rel=1e-3)
    assert abs(peak - 0.3 * 400) <= 2
    assert steps[-1] == pytest.approx(0.1 / 25 / 1e4, rel=0.05)
    assert all(g["momentum"] == 0.9 for g in opt.param_groups)  # momentum not cycled


@pytest.mark.parametrize("cond,epochs", [("scrE", 160), ("scrB", 320), ("scrB", 241)])
def test_scratch_step_schedules(cond, epochs):
    s, _, info, _ = lrs_per_epoch(cond, epochs, steps=1)
    m1, m2 = int(epochs * 0.5), int(epochs * 0.75)
    assert info.milestones == [m1, m2]
    assert s[0] == pytest.approx(0.1) and s[m1 - 1] == pytest.approx(0.1)
    assert s[m1] == pytest.approx(0.01) and s[m2] == pytest.approx(0.001)


# ---------------------------------------------------------------- registry

def test_registry_grid():
    reg = build_registry()
    core = [r for r in reg if r.tier in ("A", "B")]
    assert len(core) == 44
    assert len([r for r in core if r.kind == "base"]) == 2
    assert len([r for r in core if r.kind == "st"]) == 24
    assert len([r for r in core if r.kind == "un"]) == 18
    assert len({r.run_id for r in reg}) == len(reg)
    tier_c = [r.run_id for r in reg if r.tier == "C"]
    assert len(tier_c) == 1 + 9 + 12 + 9
    assert tier_c[:4] == ["c10_vgg16_s2_base", "c10_vgg16_s2_un95_ftsmall", "c10_vgg16_s2_un95_ftlarge",
                          "c10_vgg16_s2_un95_scrE"]
    # every unstructured cell has all 4 conditions for seeds 0, 1, 2
    un = [r for r in reg if r.kind == "un"]
    assert len(un) == 3 * 3 * 4
    tier_d = [r for r in reg if r.tier == "D"]
    assert len(tier_d) == 9 and {r.kind for r in tier_d} == {"ul"}
    assert parse_run_id("c10_vgg16_s1_ul95_scrE") == {"seed": 1, "kind": "ul", "ratio": 95, "condition": "scrE"}
    assert parse_run_id("c10_vgg16_s1_un95_scrE")["kind"] == "un"
    for r in reg:
        assert parse_run_id(r.run_id)["condition"] == r.condition
        if r.kind != "base":
            assert r.deps == [f"c10_vgg16_s{r.seed}_base"]
        if r.kind == "st" and r.condition == "scrB":
            assert r.epochs == 320
    assert {r.condition for r in reg if r.kind == "un" and r.tier == "B"} == {"ftsmall", "ftlarge", "scrE"}
    assert "c10_vgg16_s0_st50_scrB" in {r.run_id for r in reg}
    assert "c10_vgg16_s1_un95_ftlarge" in {r.run_id for r in reg}


def test_ftrewind_schedule_identical_to_scratch_e():
    """FT-rewind-160 differs from Scratch-E only in the starting weights: same LR at every step."""
    s_rw, steps_rw, info_rw, _ = lrs_per_epoch("ftrw160", 160, steps=3)
    s_e, steps_e, info_e, _ = lrs_per_epoch("scrE", 160, steps=3)
    assert info_rw.milestones == info_e.milestones == [80, 120]
    assert steps_rw == steps_e
    assert initial_lr("ftrw160") == initial_lr("scrE") == 0.1


def test_tier_e_grid():
    reg = build_registry()
    e = [r for r in reg if r.tier == "E"]
    assert len(e) == 3 + 12
    scrb = [r for r in e if r.condition == "scrB"]
    assert {(r.kind, r.ratio, r.seed) for r in scrb} == {("ul", 95, s) for s in (0, 1, 2)}
    assert all(r.epochs == 320 for r in scrb)          # layer-wise 95%: uncapped estimate far above the cap
    rw = [r for r in e if r.condition == "ftrw160"]
    assert {(r.kind, r.ratio) for r in rw} == {("st", 30), ("st", 50), ("st", 70), ("ul", 95)}
    assert {r.seed for r in rw} == {0, 1, 2} and all(r.epochs == 160 for r in rw)
    assert parse_run_id("c10_vgg16_s2_st70_ftrw160") == {"seed": 2, "kind": "st", "ratio": 70,
                                                         "condition": "ftrw160"}
    assert len(reg) == 84 + 15 and len({r.run_id for r in reg}) == len(reg)


def test_ftrewind_starts_from_inherited_weights(tmp_path):
    """The worker builds ftrw160 from pruned_init.pt (like FT-*), not from a fresh init (like Scratch-*)."""
    from prunelab.models import VGG
    from prunelab.prune import make_pruned_cell
    from prunelab.registry import get_run
    from prunelab.worker import make_builder
    torch.manual_seed(0)
    info = make_pruned_cell(VGG().state_dict(), "st", 50, tmp_path, "c10_vgg16_s0_st50", "c10_vgg16_s0_base")
    init = torch.load(tmp_path / "pruned_init.pt", weights_only=True)
    torch.manual_seed(123)
    m_rw = make_builder(get_run("c10_vgg16_s0_st50_ftrw160"), tmp_path)()
    m_e = make_builder(get_run("c10_vgg16_s0_st50_scrE"), tmp_path)()
    k = "features.0.weight"
    assert torch.equal(m_rw.state_dict()[k], init[k])
    assert not torch.equal(m_e.state_dict()[k], init[k])
    assert m_rw.cfg == m_e.cfg == info["cfg"]
