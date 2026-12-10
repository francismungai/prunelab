"""VGG(cfg), structured round-trip and channel counts, unstructured sparsity and masks."""
import copy

import pytest
import torch
import torch.nn.functional as F

from conftest import TINY_CFG
from prunelab import config as C
from prunelab import prune as P
from prunelab.models import VGG, cfg_from_model, conv_channels, load_arch, save_arch


# ---------------------------------------------------------------- 1. forward shapes + cfg round trip

def test_vgg16_forward_shapes_and_structure():
    m = VGG()
    assert len(conv_channels(m.cfg)) == 13
    assert m.classifier.in_features == 512 and m.classifier.out_features == 10
    out = m(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)
    assert cfg_from_model(m) == C.VGG16_CFG


def test_init_scheme():
    torch.manual_seed(0)
    m = VGG()
    bn = m.features[1]
    assert torch.all(bn.weight == 1) and torch.all(bn.bias == 0)
    assert abs(float(m.classifier.weight.detach().std()) - 0.01) < 0.002
    assert torch.all(m.classifier.bias == 0)
    conv = m.features[0]  # kaiming fan_out: std = sqrt(2 / (out * k * k))
    assert abs(float(conv.weight.detach().std()) - (2 / (64 * 9)) ** 0.5) < 0.01


def test_channels_last_forward_matches():
    torch.manual_seed(0)
    m = VGG(TINY_CFG).eval()
    x = torch.randn(4, 3, 32, 32)
    ref = m(x)
    m2 = copy.deepcopy(m).to(memory_format=torch.channels_last)
    assert torch.allclose(ref, m2(x.contiguous(memory_format=torch.channels_last)), atol=1e-5)


def test_structured_cfg_round_trip(tmp_path):
    torch.manual_seed(0)
    base = VGG().eval()
    pruned = P.structured_prune(base, 50)
    cfg = cfg_from_model(pruned)
    save_arch(tmp_path / "arch.json", cfg)
    cfg2 = load_arch(tmp_path / "arch.json")
    assert cfg2 == cfg
    rebuilt = VGG(cfg2, init_weights=False)
    rebuilt.load_state_dict(pruned.state_dict(), strict=True)  # shapes match
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(rebuilt.eval()(x), pruned.eval()(x), atol=1e-5)


# ---------------------------------------------------------------- 2. structured channel counts

EXPECTED = {
    30: [44, 44, 89, 89, 179, 179, 179, 358, 358, 358, 358, 358, 358],
    50: [32, 32, 64, 64, 128, 128, 128, 256, 256, 256, 256, 256, 256],
    70: [19, 19, 38, 38, 76, 76, 76, 153, 153, 153, 153, 153, 153],
}


@pytest.mark.parametrize("ratio", [30, 50, 70])
def test_structured_channel_counts(ratio):
    torch.manual_seed(0)
    base = VGG().eval()
    pruned = P.structured_prune(base, ratio)
    ch = conv_channels(cfg_from_model(pruned))
    assert ch == EXPECTED[ratio]
    assert ch == conv_channels(P.expected_struct_cfg(ratio))
    assert pruned.classifier.out_features == 10           # classifier output never pruned
    assert pruned.classifier.in_features == ch[-1]
    for m in pruned.modules():                             # BN pruned through the dependency graph
        if isinstance(m, torch.nn.BatchNorm2d):
            assert m.num_features in EXPECTED[ratio]


def test_structured_keeps_highest_l1_filters():
    torch.manual_seed(0)
    base = VGG().eval()
    pruned = P.structured_prune(base, 50)
    w = base.features[0].weight.detach()
    l1 = w.abs().flatten(1).sum(1)
    keep = torch.sort(torch.topk(l1, 32).indices).values
    assert torch.equal(pruned.features[0].weight.detach(), w[keep])


def test_structured_prune_is_deterministic():
    torch.manual_seed(0)
    base = VGG().eval()
    a = P.structured_prune(base, 30).state_dict()
    b = P.structured_prune(base, 30).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- 3. unstructured

@pytest.mark.parametrize("sparsity", [50, 95])
def test_unstructured_global_sparsity(sparsity):
    torch.manual_seed(0)
    base = VGG()
    masks = P.compute_unstructured_masks(base, sparsity)
    m = P.apply_masks(copy.deepcopy(base), masks)
    assert abs(P.weight_sparsity(m) - sparsity / 100) < 1e-3
    # BN weights and biases untouched
    assert set(masks) == {n for n, _ in P.prunable_modules(base)}
    assert not any("bn" in k or k.endswith("bias") for k in masks)


def test_masks_persist_through_training_and_remove_keeps_zeros(tiny_data):
    torch.manual_seed(0)
    m = VGG(TINY_CFG)
    masks = P.compute_unstructured_masks(m, 80)
    P.apply_masks(m, masks)
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    for _, x, y in tiny_data.train_batches(seed=0, epoch=0, batch_size=16):
        opt.zero_grad()
        F.cross_entropy(m(x), y).backward()
        opt.step()
    mods = dict(m.named_modules())
    for name, mask in masks.items():
        assert torch.all(mods[name].weight[~mask] == 0), name
    P.remove_masks(m)
    assert not P.is_masked(m)
    for name, mask in masks.items():
        assert torch.all(mods[name].weight[~mask] == 0), name
    assert abs(P.weight_sparsity(m) - 0.8) < 1e-3


def test_make_pruned_cells(tmp_path):
    torch.manual_seed(0)
    sd = VGG().state_dict()
    st = P.make_pruned_cell(sd, "st", 70, tmp_path / "st70")
    assert (tmp_path / "st70" / "arch.json").is_file() and (tmp_path / "st70" / "pruned_init.pt").is_file()
    assert st["scrB_epochs"] == 320 and st["scrB_epochs_uncapped"] > 320
    un = P.make_pruned_cell(sd, "un", 50, tmp_path / "un50")
    assert (tmp_path / "un50" / "mask.pt").is_file()
    assert abs(un["weight_sparsity"] - 0.5) < 1e-3
    assert un["macs_effective"] < un["macs_full"]
    assert P.cell_complete(tmp_path / "un50")


def test_layerwise_masks_same_density_every_layer(tmp_path):
    """Layer-wise pruning removes the same fraction from every conv + linear layer."""
    torch.manual_seed(0)
    base = VGG()
    masks = P.compute_layerwise_masks(base, 95)
    assert set(masks) == {n for n, _ in P.prunable_modules(base)}
    for name, mk in masks.items():
        assert abs(mk.float().mean().item() - 0.05) < 1e-3 + 1 / mk.numel(), name
    m = P.apply_masks(copy.deepcopy(base), masks)
    assert abs(P.weight_sparsity(m) - 0.95) < 1e-3
    info = P.make_pruned_cell(base.state_dict(), "ul", 95, tmp_path / "ul95")
    assert info["kind"] == "ul" and abs(info["weight_sparsity"] - 0.95) < 1e-3
    # effective MACs ≈ 5% of dense (same density everywhere; BN/pool MACs are not pruned), unlike global pruning
    assert 0.05 <= info["macs_effective"] / info["macs_full"] < 0.06
