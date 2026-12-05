"""Training, the validation accuracy gate, and checkpoints.

All models share one budget (Adam, lr 1e-3, batch 128, 5 epochs). The order
seed -> build model -> optimiser -> dataloader is load-bearing: model init draws from the
global torch RNG, so reordering would change every trained weight.

The gate is evaluated on the 5k validation split, never on the 2,000-image eval set that
every transfer number is measured on.
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from advtransfer import config, data, models

logger = logging.getLogger(__name__)


class GateError(RuntimeError):
    """A model fell below the validation gate. Fix the budget/architecture; never re-seed."""


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def checkpoint_path(model_name: str, replicate: int) -> Path:
    return config.CHECKPOINT_DIR / f"{model_name}_r{replicate}.pt"


def accuracy(model: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    return float((models.predict(model, images) == labels).float().mean())


def train_one(model_name: str, replicate: int) -> tuple[nn.Module, dict[str, Any]]:
    """Train one (model, replicate); return the model in eval mode and its record.

    Raises:
        GateError: validation accuracy below ``config.MIN_CLEAN_ACCURACY``.
    """
    seed = config.seed_for(model_name, replicate)

    # --- fixed order, see module docstring ---
    seed_everything(seed)
    model = models.build_model(model_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loader = data.train_dataloader(seed)
    # -----------------------------------------

    logger.info("training %s r%d (seed %d)", model_name, replicate, seed)
    started = time.perf_counter()
    model.train()
    for epoch in range(config.EPOCHS):
        running, batches = 0.0, 0
        for images, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(images), targets)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            running += float(loss)
            batches += 1
        logger.info("  epoch %d/%d: loss %.4f", epoch + 1, config.EPOCHS, running / batches)
    model.eval()

    record = {
        "model": model_name,
        "replicate": replicate,
        "seed": seed,
        "val_accuracy": accuracy(model, *data.val_tensors()),
        "eval_accuracy": accuracy(model, *data.eval_tensors()),
        "n_parameters": models.n_parameters(model),
        "wall_clock_s": round(time.perf_counter() - started, 1),
    }
    if record["val_accuracy"] < config.MIN_CLEAN_ACCURACY:
        raise GateError(
            f"{model_name} replicate {replicate} (seed {seed}) reached "
            f"{record['val_accuracy']:.2%} validation accuracy, below the "
            f"{config.MIN_CLEAN_ACCURACY:.0%} gate. Do not re-seed until it passes; change "
            f"the budget or architecture and retrain every model."
        )
    return model, record


def save_checkpoint(model: nn.Module, record: dict[str, Any]) -> None:
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(record["model"], record["replicate"])
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")


def load_checkpoint(model_name: str, replicate: int) -> nn.Module:
    """Load trained weights, returned in eval mode."""
    path = checkpoint_path(model_name, replicate)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}; run 01_train.ipynb first")
    model = models.build_model(model_name)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def load_record(model_name: str, replicate: int) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(
        checkpoint_path(model_name, replicate).with_suffix(".json").read_text()
    )
    return record
