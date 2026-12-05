"""MNIST: the fixed 55k/5k train/validation split and the fixed 2,000-image eval set.

The only transform is ``ToTensor``, so tensors are raw [0, 1] pixels. Normalization lives
inside each model, which keeps epsilon in the same pixel units for every architecture.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import MNIST

from advtransfer import config

MnistItem = tuple[torch.Tensor, int]


def _mnist(*, train: bool) -> MNIST:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return MNIST(
        root=str(config.DATA_DIR), train=train, download=True, transform=transforms.ToTensor()
    )


def split_indices() -> tuple[np.ndarray, np.ndarray]:
    """(train, validation) indices, from ``config.SPLIT_SEED`` alone."""
    permutation = np.random.default_rng(config.SPLIT_SEED).permutation(config.MNIST_TRAIN_TOTAL)
    return permutation[: config.TRAIN_SIZE], permutation[config.TRAIN_SIZE :]


def train_val_datasets() -> tuple[Subset[MnistItem], Subset[MnistItem]]:
    full = _mnist(train=True)
    train_idx, val_idx = split_indices()
    return Subset(full, train_idx.tolist()), Subset(full, val_idx.tolist())


def train_dataloader(seed: int) -> DataLoader[MnistItem]:
    """Shuffled training loader whose order is fixed by ``seed``."""
    train, _ = train_val_datasets()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        train, batch_size=config.BATCH_SIZE, shuffle=True, generator=generator, num_workers=0
    )


def as_tensors(dataset: Dataset[MnistItem]) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialise a dataset as one (images, labels) pair, in order."""
    loader: DataLoader[MnistItem] = DataLoader(
        dataset,
        batch_size=len(dataset),  # type: ignore[arg-type]
        shuffle=False,
    )
    images, labels = next(iter(loader))
    return images, labels


def val_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    return as_tensors(train_val_datasets()[1])


def eval_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    """The first 2,000 test images, canonical order. Row i is test image i everywhere."""
    test = _mnist(train=False)
    images, labels = as_tensors(Subset(test, list(range(config.EVAL_SET_SIZE))))
    if images.min() < config.PIXEL_MIN or images.max() > config.PIXEL_MAX:
        raise ValueError("eval images left [0, 1]; normalization leaked into the data path")
    return images, labels
