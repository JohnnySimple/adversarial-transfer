"""Every experiment constant, in one place.

Values come from the threat model and setup in CLAUDE.md (sections 3-4). Changing one
changes what is being measured.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# --- Paths ---------------------------------------------------------------------------

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
CHECKPOINT_DIR: Final[Path] = PROJECT_ROOT / "checkpoints"
RESULTS_DIR: Final[Path] = PROJECT_ROOT / "results"

# --- Models and seeds ----------------------------------------------------------------

#: Canonical order: fixes row/column order of every 5x5 matrix and the seed scheme.
MODEL_NAMES: Final[tuple[str, ...]] = ("cnn_a", "cnn_a_s2", "cnn_b", "lenet", "mlp")

#: Same architecture, different seed: the H5 pair.
SEED_TWIN_PAIR: Final[tuple[str, str]] = ("cnn_a", "cnn_a_s2")

#: seed = BASE + replicate * REPLICATE_STRIDE + model_index * MODEL_STRIDE.
MODEL_SEED_BASE: Final[int] = 20_260_000
MODEL_SEED_REPLICATE_STRIDE: Final[int] = 1_000
MODEL_SEED_MODEL_STRIDE: Final[int] = 100

#: One replicate: H1-H4 are tested across pairs/images within a run, so replicates are
#: not required by their decision rules. The cost is H5, which rests on a single seed
#: pair and is reported as a demonstration. Set to 3 to restore replication.
N_REPLICATES: Final[int] = 1

# --- Data ----------------------------------------------------------------------------

MNIST_TRAIN_TOTAL: Final[int] = 60_000
TRAIN_SIZE: Final[int] = 55_000
VAL_SIZE: Final[int] = 5_000

#: Split seed is independent of model seeds: every model trains on the same partition.
SPLIT_SEED: Final[int] = 20_261_105

#: Evaluation set = the FIRST 2,000 test images, canonical order, for everything.
EVAL_SET_SIZE: Final[int] = 2_000

#: Applied inside each model, never in the dataset transform.
MNIST_MEAN: Final[float] = 0.1307
MNIST_STD: Final[float] = 0.3081

# --- Training ------------------------------------------------------------------------

LEARNING_RATE: Final[float] = 1e-3
BATCH_SIZE: Final[int] = 128
EPOCHS: Final[int] = 5

#: Validation-split admission gate. A failure halts; never re-seed until it passes.
MIN_CLEAN_ACCURACY: Final[float] = 0.97

# --- Threat model / attacks ----------------------------------------------------------

ATTACKS: Final[tuple[str, ...]] = ("fgsm", "pgd")
EPSILONS: Final[tuple[float, ...]] = (0.1, 0.2, 0.3)

PIXEL_MIN: Final[float] = 0.0
PIXEL_MAX: Final[float] = 1.0

PGD_STEPS: Final[int] = 40
PGD_STEP_SIZE_FACTOR: Final[float] = 2.5  # step = 2.5 * eps / 40
PGD_RANDOM_START: Final[bool] = True

#: Seed base for PGD random starts; see ``attack_seed`` below.
ATTACK_SEED_BASE: Final[int] = 20_261_205

#: Float32 slack on the epsilon-ball check, nothing more.
EPS_BALL_TOLERANCE: Final[float] = 1e-6

#: Fixed batch size for every attack, gradient and prediction on the eval set. MaxPool2d
#: ties (frequent on MNIST's flat background) get a different subgradient for small
#: batches (<= 8) than large ones (>= 16) on CPU. A size dividing 2,000 evenly means every
#: image goes through the same kernel path, with no short trailing batch.
ATTACK_BATCH_SIZE: Final[int] = 500

# --- Metrics and analysis ------------------------------------------------------------

#: Gradients with norm at or below this make cosine undefined: excluded and counted.
GRAD_NORM_FLOOR: Final[float] = 1e-12

#: Bootstrap CIs for every pair-level correlation (n = 20 pairs is small).
N_BOOTSTRAP: Final[int] = 10_000
CI_LEVEL: Final[float] = 0.95
BOOTSTRAP_SEED: Final[int] = 20_261_123

#: A cell is saturated if every off-diagonal transfer success is at or above this.
SATURATION_THRESHOLD: Final[float] = 0.99

DEVICE: Final[str] = "cpu"

# --- Derived -------------------------------------------------------------------------

N_MODELS: Final[int] = len(MODEL_NAMES)
N_ORDERED_PAIRS: Final[int] = N_MODELS * (N_MODELS - 1)

assert TRAIN_SIZE + VAL_SIZE == MNIST_TRAIN_TOTAL
assert EVAL_SET_SIZE % ATTACK_BATCH_SIZE == 0


def pgd_step_size(epsilon: float) -> float:
    return PGD_STEP_SIZE_FACTOR * epsilon / PGD_STEPS


def seed_for(model_name: str, replicate: int) -> int:
    """Training seed for (model, replicate). The only place seeds are decided."""
    if model_name not in MODEL_NAMES or not 0 <= replicate < N_REPLICATES:
        raise ValueError(f"no seed for {model_name!r} replicate {replicate}")
    return (
        MODEL_SEED_BASE
        + replicate * MODEL_SEED_REPLICATE_STRIDE
        + MODEL_NAMES.index(model_name) * MODEL_SEED_MODEL_STRIDE
    )


def attack_seed(source: str, epsilon: float, replicate: int) -> int:
    """Seed for the PGD random start of one (source, epsilon, replicate)."""
    return (
        ATTACK_SEED_BASE
        + replicate * MODEL_SEED_REPLICATE_STRIDE
        + MODEL_NAMES.index(source) * MODEL_SEED_MODEL_STRIDE
        + EPSILONS.index(epsilon)
    )
