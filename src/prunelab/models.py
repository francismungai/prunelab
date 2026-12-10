"""VGG-16-BN, CIFAR variant (Liu et al. 2019 / network-slimming), constructible from a channel cfg."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Union

import torch
import torch.nn as nn

from . import config as C

CfgT = List[Union[int, str]]


class VGG(nn.Module):
    """13 conv(3x3, pad 1, no bias) + BN + ReLU blocks per `cfg`, global avg pool, Linear(cfg[-1] -> classes)."""

    def __init__(self, cfg: Sequence[Union[int, str]] | None = None, num_classes: int = C.NUM_CLASSES,
                 init_weights: bool = True):
        super().__init__()
        self.cfg: CfgT = list(cfg) if cfg is not None else list(C.VGG16_CFG)
        layers: list[nn.Module] = []
        in_c = 3
        for v in self.cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                v = int(v)
                layers += [nn.Conv2d(in_c, v, kernel_size=3, padding=1, bias=False),
                           nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                in_c = v
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_c, num_classes)
        if init_weights:
            self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def cfg_from_model(model: nn.Module) -> CfgT:
    """Read the (possibly pruned) channel config back from a VGG's feature stack."""
    cfg: CfgT = []
    for m in model.features:
        if isinstance(m, nn.Conv2d):
            cfg.append(int(m.out_channels))
        elif isinstance(m, nn.MaxPool2d):
            cfg.append("M")
    return cfg


def conv_channels(cfg: Sequence[Union[int, str]]) -> List[int]:
    return [int(v) for v in cfg if v != "M"]


def save_arch(path: Union[str, Path], cfg: Sequence[Union[int, str]]) -> None:
    from .checkpoint import atomic_write_json
    atomic_write_json(path, {"cfg": list(cfg)})


def load_arch(path: Union[str, Path]) -> CfgT:
    with open(path, "r", encoding="utf-8") as f:
        return list(json.load(f)["cfg"])
