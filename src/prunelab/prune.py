"""Structured (filter) and unstructured (weight) pruning, plus pruned-cell I/O.

Structured: Torch-Pruning 1.6.1 `tp.pruner.BasePruner` (MetaPruner/MagnitudePruner are deprecated
aliases of it), local (non-global) pruning with a uniform `pruning_ratio` per conv layer, classifier
output ignored. Importance = L1 norm of each conv filter's own weights (Li et al. 2017). Torch-Pruning
keeps `int(C * (1 - ratio))` channels per layer.

Unstructured: global L1 magnitude over all conv + linear weights (`prune.global_unstructured`),
masks saved to mask.pt and re-applied with `prune.custom_from_mask`. Kind "ul" (extension)
uses layer-wise L1 magnitude instead (same fraction removed from every conv + linear layer).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune

from . import config as C
from .checkpoint import atomic_torch_save, atomic_write_json, read_json, torch_load
from .models import VGG, CfgT, cfg_from_model, save_arch

# ================================================================ structured


def expected_struct_cfg(ratio_pct: int, base_cfg: Sequence = C.VGG16_CFG) -> CfgT:
    """Channel counts Torch-Pruning produces: keep int(C * (1 - r)) filters in every conv layer."""
    r = ratio_pct / 100.0
    return [v if v == "M" else int(int(v) * (1 - r)) for v in base_cfg]


def _l1_filter_importance_cls():
    import torch_pruning as tp

    class L1FilterImportance(tp.importance.Importance):
        """Li et al. (2017): importance of a filter = sum |W| of that conv filter only."""

        def __call__(self, group):
            dep, idxs = group[0]
            layer = dep.layer if hasattr(dep, "layer") else dep.target.module
            fn = dep.pruning_fn if hasattr(dep, "pruning_fn") else dep.handler
            if not isinstance(layer, nn.Conv2d) or fn != tp.prune_conv_out_channels:
                raise RuntimeError(f"unexpected root in pruning group: {layer} / {fn}")
            w = layer.weight.detach()[idxs].flatten(1)
            return w.abs().sum(1)

    return L1FilterImportance


def structured_prune(model: VGG, ratio_pct: int) -> VGG:
    """Return a filter-pruned deep copy of `model` (on CPU, eval mode)."""
    import torch_pruning as tp

    m = copy.deepcopy(model).cpu().eval()
    m = m.to(memory_format=torch.contiguous_format)
    example = torch.zeros(C.INPUT_SHAPE)
    pruner = tp.pruner.BasePruner(
        m, example, importance=_l1_filter_importance_cls()(), global_pruning=False,
        pruning_ratio=ratio_pct / 100.0, ignored_layers=[m.classifier], iterative_steps=1, round_to=None)
    pruner.step()
    m.cfg = cfg_from_model(m)
    return m


def rebuild_and_verify(pruned: nn.Module, cfg: CfgT, num_classes: int = C.NUM_CLASSES) -> VGG:
    """Build VGG(cfg) and load the pruned state_dict strictly (shape check)."""
    fresh = VGG(cfg, num_classes=num_classes, init_weights=False)
    fresh.load_state_dict(pruned.state_dict(), strict=True)
    return fresh


# ================================================================ unstructured


def prunable_modules(model: nn.Module) -> List[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def _effective_weight(m: nn.Module) -> torch.Tensor:
    return m.weight  # with a prune hook, .weight is weight_orig * weight_mask


def compute_unstructured_masks(model: nn.Module, sparsity_pct: int) -> Dict[str, torch.Tensor]:
    """Global L1 magnitude masks over all conv + linear weights. Keys: module names. True = kept."""
    m = copy.deepcopy(model).cpu()
    mods = prunable_modules(m)
    tprune.global_unstructured([(mod, "weight") for _, mod in mods], pruning_method=tprune.L1Unstructured,
                               amount=sparsity_pct / 100.0)
    masks = {name: mod.weight_mask.detach().clone().bool() for name, mod in mods}
    return masks


def compute_layerwise_masks(model: nn.Module, sparsity_pct: int) -> Dict[str, torch.Tensor]:
    """Layer-wise L1 magnitude masks (extension): every conv + linear layer loses the same fraction of
    its own smallest-|w| weights (`prune.l1_unstructured` per module). Keys: module names. True = kept."""
    m = copy.deepcopy(model).cpu()
    mods = prunable_modules(m)
    for _, mod in mods:
        tprune.l1_unstructured(mod, "weight", amount=sparsity_pct / 100.0)
    return {name: mod.weight_mask.detach().clone().bool() for name, mod in mods}


def apply_masks(model: nn.Module, masks: Dict[str, torch.Tensor]) -> nn.Module:
    """Fix the sparsity pattern with prune.custom_from_mask (weight = weight_orig * mask)."""
    mods = dict(model.named_modules())
    for name, mask in masks.items():
        mod = mods[name]
        tprune.custom_from_mask(mod, "weight", mask.to(device=mod.weight.device, dtype=mod.weight.dtype))
    return model


def is_masked(model: nn.Module) -> bool:
    return any(hasattr(m, "weight_mask") for m in model.modules())


def remove_masks(model: nn.Module) -> nn.Module:
    """prune.remove on every masked module: dense weights that contain the zeros."""
    for m in model.modules():
        if hasattr(m, "weight_mask") and hasattr(m, "weight_orig"):
            tprune.remove(m, "weight")
    return model


def weight_sparsity(model: nn.Module) -> float:
    """Global fraction of zeros over conv + linear weights (effective weights)."""
    zeros = total = 0
    for _, m in prunable_modules(model):
        w = _effective_weight(m)
        zeros += int((w == 0).sum())
        total += w.numel()
    return zeros / max(total, 1)


def save_masks(path: Union[str, Path], masks: Dict[str, torch.Tensor]) -> None:
    atomic_torch_save({k: v.cpu() for k, v in masks.items()}, path)


def load_masks(path: Union[str, Path]) -> Dict[str, torch.Tensor]:
    return {k: v.bool() for k, v in torch_load(path).items()}


# ================================================================ pruned cells

def cell_complete(cell_dir: Union[str, Path]) -> bool:
    return (Path(cell_dir) / "prune_info.json").is_file()


def make_pruned_cell(base_state_dict: dict, kind: str, ratio_pct: int, cell_dir: Union[str, Path],
                     cell_id: str = "", base_run_id: str = "", base_cfg: Sequence = C.VGG16_CFG) -> dict:
    """Prune a trained baseline once and write arch.json|mask.pt, pruned_init.pt, prune_info.json.

    prune_info.json is written last and marks the cell as complete. Deterministic given the baseline.
    """
    from .measure import count_macs, effective_macs, count_params, count_nonzero_params
    from .schedules import scratch_b_epochs

    cell_dir = Path(cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    base = VGG(base_cfg, init_weights=False)
    base.load_state_dict(base_state_dict, strict=True)
    base.eval()
    macs_full, params_full = count_macs(base)

    if kind == "st":
        pruned = structured_prune(base, ratio_pct)
        cfg = cfg_from_model(pruned)
        rebuilt = rebuild_and_verify(pruned, cfg)
        exp = expected_struct_cfg(ratio_pct, base_cfg)
        if cfg != exp:
            raise RuntimeError(f"structured pruning produced {cfg}, expected {exp}")
        save_arch(cell_dir / "arch.json", cfg)
        atomic_torch_save(rebuilt.state_dict(), cell_dir / "pruned_init.pt")
        macs_pruned, params_pruned = count_macs(rebuilt)
        info = {"kind": "st", "ratio": ratio_pct, "cfg": cfg, "macs_full": macs_full,
                "macs_pruned": macs_pruned, "macs_effective": macs_pruned,
                "params_full": params_full, "params": params_pruned, "nnz_params": params_pruned}
    elif kind in ("un", "ul"):
        masks = (compute_unstructured_masks(base, ratio_pct) if kind == "un"
                 else compute_layerwise_masks(base, ratio_pct))
        model = apply_masks(copy.deepcopy(base), masks)
        remove_masks(model)
        sp = weight_sparsity(model)
        if abs(sp - ratio_pct / 100.0) > 1e-3:
            raise RuntimeError(f"unstructured sparsity {sp:.5f} != target {ratio_pct / 100:.3f}")
        save_masks(cell_dir / "mask.pt", masks)
        atomic_torch_save(model.state_dict(), cell_dir / "pruned_init.pt")
        macs_eff = effective_macs(model)
        info = {"kind": kind, "ratio": ratio_pct, "cfg": list(base_cfg), "macs_full": macs_full,
                "macs_pruned": macs_full, "macs_effective": macs_eff, "params_full": params_full,
                "params": count_params(model), "nnz_params": count_nonzero_params(model),
                "weight_sparsity": sp}
    else:
        raise ValueError(kind)

    capped, uncapped = scratch_b_epochs(info["macs_full"], info["macs_effective"])
    info.update({"cell_id": cell_id, "base_run_id": base_run_id, "scrB_epochs": capped,
                 "scrB_epochs_uncapped": uncapped})
    atomic_write_json(cell_dir / "prune_info.json", info)
    return info


def read_prune_info(cell_dir: Union[str, Path]) -> dict:
    info = read_json(Path(cell_dir) / "prune_info.json")
    if info is None:
        raise FileNotFoundError(f"incomplete pruned cell: {cell_dir}")
    return info
