"""CIFAR-10 pipeline on the training device.

The whole uint8 dataset lives on the device; crop/flip/normalize are batched tensor ops there.
Shuffling and augmentation randomness come from a seeded CPU `torch.Generator` that is re-seeded
per epoch from (seed, epoch). The data order is therefore a pure function of (seed, epoch, batch),
which makes resuming in the middle of an epoch exact without storing generator state.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Optional, Tuple

import torch
import torch.nn.functional as F

from . import config as C


def epoch_seed(seed: int, epoch: int) -> int:
    return (int(seed) * 1_000_003 + int(epoch) * 7919 + 12345) % (2**63 - 1)


class CIFAR10Device:
    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor,
                 test_y: torch.Tensor, device: torch.device | str = "cpu", channels_last: bool = True):
        assert train_x.dtype == torch.uint8 and train_x.shape[1:] == (3, 32, 32)
        self.device = torch.device(device)
        self.train_x = train_x.to(self.device)
        self.train_y = train_y.long().to(self.device)
        self.test_x = test_x.to(self.device)
        self.test_y = test_y.long().to(self.device)
        self.channels_last = channels_last
        self.mean = torch.tensor(C.CIFAR10_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(C.CIFAR10_STD, device=self.device).view(1, 3, 1, 1)
        self._ar = torch.arange(32, device=self.device)

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_torchvision(cls, root: Path | str | None = None, device="cpu", n_train: Optional[int] = None,
                         n_test: Optional[int] = None, download: bool = True, **kw) -> "CIFAR10Device":
        tx, ty, vx, vy = load_cifar10_uint8(root, download=download)
        if n_train:
            tx, ty = tx[:n_train], ty[:n_train]
        if n_test:
            vx, vy = vx[:n_test], vy[:n_test]
        return cls(tx, ty, vx, vy, device=device, **kw)

    @classmethod
    def synthetic(cls, n_train: int = 64, n_test: int = 32, device="cpu", seed: int = 0, **kw) -> "CIFAR10Device":
        """Random images with a learnable signal (class-dependent brightness) for fast CPU tests."""
        g = torch.Generator().manual_seed(seed)
        ty = torch.randint(0, C.NUM_CLASSES, (n_train,), generator=g)
        vy = torch.randint(0, C.NUM_CLASSES, (n_test,), generator=g)

        def mk(y):
            x = torch.randint(0, 128, (len(y), 3, 32, 32), generator=g)
            x = x + (y.view(-1, 1, 1, 1) * 12)
            return x.clamp(0, 255).to(torch.uint8)

        return cls(mk(ty), ty, mk(vy), vy, device=device, **kw)

    # ------------------------------------------------------------ properties
    @property
    def n_train(self) -> int:
        return int(self.train_x.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.test_x.shape[0])

    def num_batches(self, batch_size: int) -> int:
        return math.ceil(self.n_train / batch_size)

    # ------------------------------------------------------------ transforms
    def normalize(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = (x_uint8.float().div_(255.0) - self.mean) / self.std
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def augment(self, x: torch.Tensor, dy: torch.Tensor, dx: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
        """Random crop 32x32 from 4-pixel zero-padded image at offsets (dy, dx) in [0, 8], then h-flip."""
        b = x.shape[0]
        p = C.CROP_PADDING
        padded = F.pad(x, (p, p, p, p), mode="constant", value=0)
        rows = (dy.view(b, 1) + self._ar.view(1, 32))  # (B, 32)
        cols = (dx.view(b, 1) + self._ar.view(1, 32))
        bi = torch.arange(b, device=x.device).view(b, 1, 1, 1)
        ci = torch.arange(3, device=x.device).view(1, 3, 1, 1)
        out = padded[bi, ci, rows.view(b, 1, 32, 1), cols.view(b, 1, 1, 32)]
        out = torch.where(flip.view(b, 1, 1, 1), out.flip(3), out)
        return out

    # ------------------------------------------------------------ iteration
    def epoch_plan(self, seed: int, epoch: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(epoch_seed(seed, epoch))
        n = self.n_train
        perm = torch.randperm(n, generator=g)
        dy = torch.randint(0, 2 * C.CROP_PADDING + 1, (n,), generator=g)
        dx = torch.randint(0, 2 * C.CROP_PADDING + 1, (n,), generator=g)
        flip = torch.rand(n, generator=g) < 0.5
        return perm, dy, dx, flip

    def train_batches(self, seed: int, epoch: int, batch_size: int, start_batch: int = 0
                      ) -> Iterator[Tuple[int, torch.Tensor, torch.Tensor]]:
        perm, dy, dx, flip = self.epoch_plan(seed, epoch)
        dev = self.device
        perm, dy, dx, flip = perm.to(dev), dy.to(dev), dx.to(dev), flip.to(dev)
        for b in range(start_batch, self.num_batches(batch_size)):
            sl = slice(b * batch_size, (b + 1) * batch_size)
            idx = perm[sl]
            x = self.augment(self.train_x[idx], dy[sl], dx[sl], flip[sl])
            yield b, self.normalize(x), self.train_y[idx]

    def test_batches(self, batch_size: int = C.EVAL_BATCH_SIZE) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        for i in range(0, self.n_test, batch_size):
            yield self.normalize(self.test_x[i:i + batch_size]), self.test_y[i:i + batch_size]

    def calib_batches(self, n_batches: int = C.CALIB_BATCHES, batch_size: int = C.CALIB_BATCH_SIZE
                      ) -> Iterator[torch.Tensor]:
        """Deterministic, un-augmented training images for PTQ calibration."""
        n = min(self.n_train, n_batches * batch_size)
        for i in range(0, n, batch_size):
            yield self.normalize(self.train_x[i:i + batch_size])


def load_cifar10_uint8(root: Path | str | None = None, download: bool = True):
    import torchvision
    root = Path(root) if root else C.default_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    tr = torchvision.datasets.CIFAR10(str(root), train=True, download=download)
    te = torchvision.datasets.CIFAR10(str(root), train=False, download=download)

    def conv(ds):
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(ds.targets, dtype=torch.long)
        return x, y

    tx, ty = conv(tr)
    vx, vy = conv(te)
    return tx, ty, vx, vy


def ensure_downloaded(root: Path | str | None = None) -> Path:
    """Download once (runner, before workers start) so parallel workers never race on the download."""
    import torchvision
    root = Path(root) if root else C.default_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    torchvision.datasets.CIFAR10(str(root), train=True, download=True)
    torchvision.datasets.CIFAR10(str(root), train=False, download=True)
    return root
