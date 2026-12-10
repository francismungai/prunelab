"""FX graph mode post-training static quantization."""
from __future__ import annotations

import copy
import warnings
from typing import Iterable, Optional

import torch
import torch.nn as nn

from . import config as C


def pick_engine(preferred: Optional[str] = None) -> str:
    """x86 (preferred) or fbgemm; onednn only as a local-Windows fallback for tests."""
    supported = list(torch.backends.quantized.supported_engines)
    order = [preferred] if preferred else []
    order += ["x86", "fbgemm", "onednn"]
    for e in order:
        if e and e in supported:
            return e
    raise RuntimeError(f"no usable quantized engine in {supported}")


def quantize_ptq_fx(model: nn.Module, calib_batches: Iterable[torch.Tensor], engine: Optional[str] = None
                    ) -> tuple[nn.Module, str]:
    """Return (int8 model, engine). Conv+BN+ReLU are fused by FX. Input model must have no prune hooks
    (call prune.remove first; final.pt already has masks removed)."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    from .prune import is_masked

    if is_masked(model):
        raise ValueError("call prune.remove before quantizing")
    engine = engine or pick_engine()
    torch.backends.quantized.engine = engine
    m = copy.deepcopy(model).cpu().eval().to(memory_format=torch.contiguous_format)
    example = (torch.zeros(C.INPUT_SHAPE),)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        prepared = prepare_fx(m, get_default_qconfig_mapping(engine), example)
        with torch.inference_mode():
            for x in calib_batches:
                prepared(x.cpu().contiguous())
        q = convert_fx(prepared)
    return q, engine
