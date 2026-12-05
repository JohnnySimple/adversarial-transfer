"""Untargeted L-infinity FGSM and PGD (CLAUDE.md section 3).

Threat model, as enforced here:

* **Source only.** Every attack takes exactly one model, the source. No target weights,
  gradients or logits can reach the perturbation.
* **Pixel-space budget.** epsilon is in [0, 1] pixel units (normalization is in-model).
* **True labels.** Gradients use the true label.
* **Checked output.** Every adversarial batch is checked against the epsilon-ball and
  [0, 1]. The check raises (not ``assert``), so ``python -O`` cannot disable it.
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from advtransfer import config, models

logger = logging.getLogger(__name__)


class AttackConstraintError(RuntimeError):
    """An adversarial batch left the epsilon-ball or the [0, 1] pixel range."""


def check_adversarial(images: torch.Tensor, adversarial: torch.Tensor, epsilon: float) -> None:
    linf = float((adversarial - images).abs().max())
    if linf > epsilon + config.EPS_BALL_TOLERANCE:
        raise AttackConstraintError(f"L-inf perturbation {linf:.8f} exceeds epsilon {epsilon}")
    lo, hi = float(adversarial.min()), float(adversarial.max())
    if lo < config.PIXEL_MIN or hi > config.PIXEL_MAX:
        raise AttackConstraintError(f"adversarial pixels span [{lo}, {hi}], outside [0, 1]")


def _project(adversarial: torch.Tensor, images: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Onto the epsilon-ball around ``images``, then [0, 1].

    Clamping against ``images -/+ epsilon`` (not the difference) makes one full-size PGD
    step without random start reproduce FGSM bit-for-bit.
    """
    projected = torch.max(torch.min(adversarial, images + epsilon), images - epsilon)
    return projected.clamp(config.PIXEL_MIN, config.PIXEL_MAX)


def fgsm(
    source: nn.Module, images: torch.Tensor, labels: torch.Tensor, epsilon: float
) -> torch.Tensor:
    """``clip(x + epsilon * sign(grad_x L(f_s(x), y)), 0, 1)``."""
    images = images.detach()
    grad = models.input_gradient(source, images, labels)
    adversarial = (images + epsilon * grad.sign()).clamp(config.PIXEL_MIN, config.PIXEL_MAX)
    check_adversarial(images, adversarial, epsilon)
    return adversarial.detach()


def pgd(
    source: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    *,
    generator: torch.Generator | None = None,
    steps: int = config.PGD_STEPS,
    step_size: float | None = None,
    random_start: bool = config.PGD_RANDOM_START,
) -> torch.Tensor:
    """L-inf PGD with the threat-model defaults: 40 steps of 2.5*eps/40, uniform random
    start in the epsilon-ball, projection every step.

    ``generator`` is required for the random start; the global RNG is never used, so the
    start is reproducible. The overrides (``steps``, ``step_size``, ``random_start``)
    exist only for sanity checks such as reducing PGD to FGSM.
    """
    alpha = config.pgd_step_size(epsilon) if step_size is None else step_size
    images = images.detach()
    if random_start:
        if generator is None:
            raise ValueError("pgd with random_start needs an explicit torch.Generator")
        noise = torch.rand(images.shape, generator=generator, dtype=images.dtype)
        adversarial = _project(images + (2.0 * noise - 1.0) * epsilon, images, epsilon)
    else:
        adversarial = images.clone()

    for _ in range(steps):
        grad = models.input_gradient(source, adversarial, labels)
        adversarial = _project(adversarial + alpha * grad.sign(), images, epsilon).detach()

    check_adversarial(images, adversarial, epsilon)
    return adversarial


def run_attack(
    name: str,
    source: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    *,
    seed: int,
) -> torch.Tensor:
    """Attack the full set in fixed ``config.ATTACK_BATCH_SIZE`` batches.

    Fixed batching keeps max-pool tie-breaking identical for every image (see
    ``config.ATTACK_BATCH_SIZE``). ``seed`` drives PGD's random start; one generator is
    consumed across batches in order, so the result is deterministic. FGSM ignores it.
    """
    if name not in config.ATTACKS:
        raise ValueError(f"unknown attack {name!r}; expected one of {config.ATTACKS}")
    models.assert_eval_mode(source)
    generator = torch.Generator()
    generator.manual_seed(seed)
    size = config.ATTACK_BATCH_SIZE
    out = []
    for i in range(0, len(images), size):
        x, y = images[i : i + size], labels[i : i + size]
        if name == "fgsm":
            out.append(fgsm(source, x, y, epsilon))
        else:
            out.append(pgd(source, x, y, epsilon, generator=generator))
    return torch.cat(out)
