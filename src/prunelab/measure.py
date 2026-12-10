"""Parameters, MACs and on-disk size. MACs are multiply-accumulates (FLOPs ~= 2 x MACs)."""
from __future__ import annotations

import copy
import gzip
from typing import Dict, Tuple

import torch
import torch.nn as nn

from . import config as C
from .checkpoint import state_dict_bytes


def _plain_copy(model: nn.Module) -> nn.Module:
    """CPU, eval, contiguous copy with any prune reparametrization baked in (zeros kept)."""
    from .prune import remove_masks
    m = copy.deepcopy(model).cpu().eval().to(memory_format=torch.contiguous_format)
    remove_masks(m)
    return m


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in _plain_copy(model).parameters())


def count_nonzero_params(model: nn.Module) -> int:
    return sum(int((p != 0).sum()) for p in _plain_copy(model).parameters())


def count_macs(model: nn.Module) -> Tuple[int, int]:
    """(MACs, params) at 1x3x32x32 via tp.utils.count_ops_and_params."""
    import torch_pruning as tp
    m = _plain_copy(model)
    with torch.no_grad():
        macs, params = tp.utils.count_ops_and_params(m, torch.zeros(C.INPUT_SHAPE))
    return int(macs), int(params)


def layer_macs(model: nn.Module) -> Dict[str, int]:
    import torch_pruning as tp
    m = _plain_copy(model)
    with torch.no_grad():
        _, _, lf, _ = tp.utils.count_ops_and_params(m, torch.zeros(C.INPUT_SHAPE), layer_wise=True)
    names = {mod: n for n, mod in m.named_modules()}
    return {names[mod]: int(v) for mod, v in lf.items() if v is not None and mod in names}


def effective_macs(model: nn.Module) -> int:
    """Dense MACs minus, for each conv/linear layer, layer_MACs x (1 - weight density)."""
    m = _plain_copy(model)
    total, _ = count_macs(m)
    lm = layer_macs(m)
    saved = 0.0
    for name, mod in m.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight
            density = float((w != 0).sum()) / w.numel()
            saved += lm.get(name, 0) * (1.0 - density)
    return int(round(total - saved))


def size_bytes(state_dict: dict) -> Tuple[int, int]:
    """(raw torch.save bytes, gzip-compressed bytes)."""
    raw = state_dict_bytes(state_dict)
    return len(raw), len(gzip.compress(raw, compresslevel=C.GZIP_LEVEL))


def model_report(model: nn.Module) -> dict:
    m = _plain_copy(model)
    macs, params = count_macs(m)
    raw, gz = size_bytes(m.state_dict())
    return {"params": params, "nnz_params": count_nonzero_params(m), "macs_dense": macs,
            "macs_effective": effective_macs(m), "size_fp32": raw, "size_fp32_gz": gz}
