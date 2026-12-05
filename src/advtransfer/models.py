"""The five architectures, in-model input normalization, and per-image input gradients.

Every model starts with :class:`InputNormalization`, so all five take raw [0, 1] pixels and
epsilon means the same thing for every model. ``cnn_a`` and ``cnn_a_s2`` map to the *same*
class: they differ only in training seed, which is the whole content of H5.

==========  ==========================================  =====================================
Name        Architecture                                What it varies relative to cnn_a
==========  ==========================================  =====================================
cnn_a       2x conv3x3 + max-pool + dense head          reference
cnn_a_s2    *the same class as* cnn_a                    training seed only (H5)
cnn_b       3x conv5x5, batch norm, global avg pool     kernel + normalization + head (compound)
lenet       LeNet-5 style, tanh + average pooling       activation smoothness
mlp         784-512-256-10, ReLU                        convolution vs. none
==========  ==========================================  =====================================
"""

from __future__ import annotations

import torch
from torch import nn

from advtransfer import config

N_CLASSES = 10


class InputNormalization(nn.Module):
    """Standardise [0, 1] pixels with fixed MNIST statistics, inside the model."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, mean: float = config.MNIST_MEAN, std: float = config.MNIST_STD) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class CnnA(nn.Module):
    """Reference CNN. Used for both ``cnn_a`` and ``cnn_a_s2``."""

    def __init__(self) -> None:
        super().__init__()
        self.normalize = InputNormalization()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.classifier(self.features(self.normalize(x)))
        return logits


class CnnB(nn.Module):
    """Three 5x5 convs with batch norm and a GAP head.

    A *compound* change from ``cnn_a`` (kernel size, batch norm and head all differ), so
    its behaviour must not be attributed to any single one of those factors.
    """

    def __init__(self) -> None:
        super().__init__()
        self.normalize = InputNormalization()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7
            nn.Conv2d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # global average pooling
            nn.Flatten(),
            nn.Linear(128, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.classifier(self.features(self.normalize(x)))
        return logits


class LeNet(nn.Module):
    """LeNet-5 style: tanh activations and average pooling (the smooth-activation model)."""

    def __init__(self) -> None:
        super().__init__()
        self.normalize = InputNormalization()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.AvgPool2d(2),  # 28 -> 14
            nn.Conv2d(6, 16, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(2),  # 10 -> 5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.classifier(self.features(self.normalize(x)))
        return logits


class Mlp(nn.Module):
    """Non-convolutional baseline: 784-512-256-10 with ReLU."""

    def __init__(self) -> None:
        super().__init__()
        self.normalize = InputNormalization()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.classifier(self.normalize(x))
        return logits


#: Model name -> class. ``cnn_a`` and ``cnn_a_s2`` deliberately share one entry.
ARCHITECTURES: dict[str, type[nn.Module]] = {
    "cnn_a": CnnA,
    "cnn_a_s2": CnnA,
    "cnn_b": CnnB,
    "lenet": LeNet,
    "mlp": Mlp,
}
assert tuple(ARCHITECTURES) == config.MODEL_NAMES, "registry and config.MODEL_NAMES disagree"


def build_model(name: str) -> nn.Module:
    """Construct an untrained model. Does not seed: the caller seeds first."""
    return ARCHITECTURES[name]()


def shares_architecture(first: str, second: str) -> bool:
    """Whether two model names resolve to the same class (True only for the seed twins)."""
    return ARCHITECTURES[first] is ARCHITECTURES[second]


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def assert_eval_mode(model: nn.Module) -> None:
    """Fail if ``model`` is in training mode.

    Under training-mode batch norm (``cnn_b``) each image's output and gradient would
    depend on its batch-mates, so attacks, gradients and evaluation all require eval().
    """
    if model.training:
        raise RuntimeError(f"{type(model).__name__} is in training mode; call .eval() first")


def input_gradient(model: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-image gradient of cross-entropy w.r.t. the input, from one batched backward pass.

    Valid because the summed loss is separable across samples (in eval mode):
    d(sum_i L_i)/dx_j = dL_j/dx_j. Gradients are taken w.r.t. the input only, so model
    parameters never receive a ``.grad``.

    Caveat: at exact ties inside a ``MaxPool2d`` window (common on MNIST's flat background)
    the gradient is a non-unique subgradient, and torch's CPU kernel routes it differently
    for small batches than large ones. Always call this with ``config.ATTACK_BATCH_SIZE``
    batches (see :func:`batched_input_gradient`) so every image takes the same path.
    """
    assert_eval_mode(model)
    with torch.set_grad_enabled(True):
        x = images.detach().clone().requires_grad_(True)
        loss = nn.functional.cross_entropy(model(x), labels, reduction="sum")
        (grad,) = torch.autograd.grad(loss, x)
    return grad


def batched_input_gradient(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """:func:`input_gradient` over the full set in fixed ``config.ATTACK_BATCH_SIZE`` chunks."""
    size = config.ATTACK_BATCH_SIZE
    return torch.cat(
        [
            input_gradient(model, images[i : i + size], labels[i : i + size])
            for i in range(0, len(images), size)
        ]
    )


@torch.no_grad()
def predict(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Predicted labels, in fixed ``config.ATTACK_BATCH_SIZE`` chunks, eval mode enforced."""
    assert_eval_mode(model)
    size = config.ATTACK_BATCH_SIZE
    return torch.cat(
        [model(images[i : i + size]).argmax(dim=1) for i in range(0, len(images), size)]
    )
