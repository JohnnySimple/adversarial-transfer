"""Measurements (transfer, gradient similarity, agreement) and the H1-H5 analysis helpers.

Definitions follow CLAUDE.md section 5:

* Transfer success (s -> t): among images **both** s and t classify correctly, the fraction
  whose s-crafted adversarial version fools t. Diagonal (s == t) = white-box success.
* Conditional transfer: same, restricted to images that also fooled the source.
* Gradient cosine / sign agreement: at the **clean** input, true label, on the same
  jointly-correct image set as the transfer denominator. Symmetric in (s, t).
* Clean prediction agreement: fraction of all eval images where both predict the same class.

Compute writes one tidy per-image table; everything else is derived from it, so figures
and verdicts never require re-running attacks.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch import nn

from advtransfer import attacks, config, models

logger = logging.getLogger(__name__)

SIMILARITY_METRICS = ("grad_cosine_mean", "sign_agreement", "pred_agreement")


# ======================================================================================
# Compute: per-image records
# ======================================================================================


def _gradient_similarity(
    ga: torch.Tensor, gb: torch.Tensor
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-image cosine (NaN where a gradient is ~0), all-pixel and non-zero sign agreement."""
    norm_a, norm_b = ga.norm(dim=1), gb.norm(dim=1)
    valid = (norm_a > config.GRAD_NORM_FLOOR) & (norm_b > config.GRAD_NORM_FLOOR)
    cosine = (ga * gb).sum(dim=1) / (norm_a * norm_b).clamp_min(config.GRAD_NORM_FLOOR)
    cosine = torch.where(valid, cosine, torch.full_like(cosine, float("nan")))

    same_sign = ga.sign() == gb.sign()
    sign_all = same_sign.float().mean(dim=1)
    nonzero = (ga != 0) & (gb != 0)
    sign_nonzero = (same_sign & nonzero).sum(dim=1) / nonzero.sum(dim=1).clamp_min(1)
    sign_nonzero = torch.where(nonzero.any(dim=1), sign_nonzero, float("nan"))
    return cosine.numpy(), sign_all.numpy(), sign_nonzero.numpy()


def compute_records(
    loaded: dict[str, nn.Module],
    images: torch.Tensor,
    labels: torch.Tensor,
    replicate: int,
) -> pd.DataFrame:
    """Run every attack x epsilon x source, evaluate on every target; one row per image.

    Columns: replicate, attack, epsilon, source, target, image_idx, source_correct,
    both_correct, fooled_source, transferred, pred_agree, grad_cosine, sign_agreement,
    sign_agreement_nonzero.

    ``fooled_source`` and ``transferred`` are only ever True on images the relevant models
    classified correctly on clean input: already-misclassified images never count.
    """
    names = list(loaded)
    n = len(images)
    image_idx = np.arange(n)
    preds = {m: models.predict(loaded[m], images) for m in names}
    correct = {m: (preds[m] == labels).numpy() for m in names}
    grads = {m: models.batched_input_gradient(loaded[m], images, labels).flatten(1) for m in names}

    similarity: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for a, b in itertools.combinations_with_replacement(names, 2):
        similarity[(a, b)] = similarity[(b, a)] = _gradient_similarity(grads[a], grads[b])
    excluded = {pair: int(np.isnan(sim[0]).sum()) for pair, sim in similarity.items()}
    logger.info("images excluded for near-zero gradient norm: %d total", sum(excluded.values()))

    frames = []
    for attack in config.ATTACKS:
        for eps in config.EPSILONS:
            for s in names:
                logger.info("%s eps=%.1f source=%s", attack, eps, s)
                adv = attacks.run_attack(
                    attack,
                    loaded[s],
                    images,
                    labels,
                    eps,
                    seed=config.attack_seed(s, eps, replicate),
                )
                fooled = {t: (models.predict(loaded[t], adv) != labels).numpy() for t in names}
                fooled_source = correct[s] & fooled[s]
                for t in names:
                    both = correct[s] & correct[t]
                    cosine, sign_all, sign_nonzero = similarity[(s, t)]
                    frames.append(
                        pd.DataFrame(
                            {
                                "replicate": replicate,
                                "attack": attack,
                                "epsilon": eps,
                                "source": s,
                                "target": t,
                                "image_idx": image_idx,
                                "source_correct": correct[s],
                                "both_correct": both,
                                "fooled_source": fooled_source,
                                "transferred": both & fooled[t],
                                "pred_agree": (preds[s] == preds[t]).numpy(),
                                "grad_cosine": cosine,
                                "sign_agreement": sign_all,
                                "sign_agreement_nonzero": sign_nonzero,
                            }
                        )
                    )
    return pd.concat(frames, ignore_index=True)


# ======================================================================================
# Aggregate: per-pair table
# ======================================================================================


def pair_table(per_image: pd.DataFrame) -> pd.DataFrame:
    """One row per (replicate, attack, epsilon, source, target). Diagonal = white-box."""

    def summarise(g: pd.DataFrame) -> pd.Series:
        both = g["both_correct"]
        fooled_both = both & g["fooled_source"]
        jc = g[both]
        return pd.Series(
            {
                "n_denominator": int(both.sum()),
                "transfer_success": g["transferred"].sum() / both.sum() if both.any() else np.nan,
                "conditional_transfer_success": (
                    g.loc[fooled_both, "transferred"].mean() if fooled_both.any() else np.nan
                ),
                "white_box_success": (
                    g["fooled_source"].sum() / g["source_correct"].sum()
                    if g["source_correct"].any()
                    else np.nan
                ),
                "grad_cosine_mean": jc["grad_cosine"].mean(),
                "n_cosine_excluded": int(jc["grad_cosine"].isna().sum()),
                "sign_agreement": jc["sign_agreement"].mean(),
                "sign_agreement_nonzero": jc["sign_agreement_nonzero"].mean(),
                "pred_agreement": g["pred_agree"].mean(),
            }
        )

    keys = ["replicate", "attack", "epsilon", "source", "target"]
    out = per_image.groupby(keys, sort=False).apply(summarise, include_groups=False)
    out = out.reset_index()
    out["diagonal"] = out["source"] == out["target"]
    return out


def transfer_matrix(
    pairs: pd.DataFrame,
    attack: str,
    epsilon: float,
    replicate: int = 0,
    value: str = "transfer_success",
) -> pd.DataFrame:
    """5x5 source x target matrix for one cell, rows/cols in canonical order."""
    cell = pairs[
        (pairs.attack == attack) & (pairs.epsilon == epsilon) & (pairs.replicate == replicate)
    ]
    m = cell.pivot(index="source", columns="target", values=value)
    return m.loc[list(config.MODEL_NAMES), list(config.MODEL_NAMES)]


def off_diagonal(pairs: pd.DataFrame) -> pd.DataFrame:
    return pairs[~pairs["diagonal"]]


# ======================================================================================
# Analysis: correlations, centering, AUC, saturation, H5
# ======================================================================================


def bootstrap_corr(
    x: np.ndarray, y: np.ndarray, method: str = "spearman", seed: int = config.BOOTSTRAP_SEED
) -> tuple[float, float, float]:
    """(estimate, CI low, CI high), percentile bootstrap over rows (here: model pairs)."""
    corr = stats.spearmanr if method == "spearman" else stats.pearsonr

    def estimate(a: np.ndarray, b: np.ndarray) -> float:
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return np.nan
        return float(corr(a, b)[0])

    x, y = np.asarray(x, float), np.asarray(y, float)
    point = estimate(x, y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(config.N_BOOTSTRAP, len(x)))
    boots = np.array([estimate(x[i], y[i]) for i in idx])
    tail = (1 - config.CI_LEVEL) / 2 * 100
    lo, hi = np.nanpercentile(boots, [tail, 100 - tail])
    return point, float(lo), float(hi)


def add_target_centered(pairs: pd.DataFrame, value: str = "transfer_success") -> pd.DataFrame:
    """Add ``<value>_centered``: subtract each target's mean incoming off-diagonal value
    across sources, per (replicate, attack, epsilon). Diagonal rows get NaN."""
    out = pairs.copy()
    od = off_diagonal(out)
    means = od.groupby(["replicate", "attack", "epsilon", "target"])[value].transform("mean")
    out[f"{value}_centered"] = np.nan
    out.loc[od.index, f"{value}_centered"] = od[value] - means
    return out


def is_saturated(values: pd.Series) -> bool:
    return bool((values >= config.SATURATION_THRESHOLD).all())


def correlation_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Spearman and Pearson (with bootstrap CIs) between each similarity metric and
    transfer success, raw and target-centered, over the 20 off-diagonal ordered pairs."""
    centered = off_diagonal(add_target_centered(pairs))
    rows = []
    for (rep, attack, eps), cell in centered.groupby(["replicate", "attack", "epsilon"]):
        if len(cell) != config.N_ORDERED_PAIRS:
            raise ValueError(f"expected {config.N_ORDERED_PAIRS} pairs, got {len(cell)}")
        saturated = is_saturated(cell["transfer_success"])
        for metric in SIMILARITY_METRICS:
            for outcome in ("transfer_success", "transfer_success_centered"):
                rho, rlo, rhi = bootstrap_corr(cell[metric], cell[outcome], "spearman")
                r, plo, phi = bootstrap_corr(cell[metric], cell[outcome], "pearson")
                rows.append(
                    {
                        "replicate": rep,
                        "attack": attack,
                        "epsilon": eps,
                        "metric": metric,
                        "outcome": "centered" if outcome.endswith("centered") else "raw",
                        "spearman": rho,
                        "spearman_lo": rlo,
                        "spearman_hi": rhi,
                        "pearson": r,
                        "pearson_lo": plo,
                        "pearson_hi": phi,
                        "saturated": saturated,
                    }
                )
    return pd.DataFrame(rows)


def target_variance_share(pairs: pd.DataFrame) -> pd.DataFrame:
    """Share of off-diagonal transfer variance explained by the target main effect
    (between-target sum of squares / total), per cell. Quantifies H4."""
    rows = []
    for (rep, attack, eps), cell in off_diagonal(pairs).groupby(["replicate", "attack", "epsilon"]):
        v = cell["transfer_success"]
        target_mean = cell.groupby("target")["transfer_success"].transform("mean")
        ss_total = ((v - v.mean()) ** 2).sum()
        ss_target = ((target_mean - v.mean()) ** 2).sum()
        rows.append(
            {
                "replicate": rep,
                "attack": attack,
                "epsilon": eps,
                "target_variance_share": ss_target / ss_total if ss_total > 0 else np.nan,
                "saturated": is_saturated(v),
            }
        )
    return pd.DataFrame(rows)


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties get half credit). NaN if one class."""
    labels = np.asarray(labels, bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = stats.rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_image_auc(per_image: pd.DataFrame) -> pd.DataFrame:
    """Within each off-diagonal pair: AUC of gradient cosine for predicting 'transferred',
    over jointly-correct images with a defined cosine. One row per (pair, attack, eps)."""
    df = per_image[
        (per_image.source != per_image.target)
        & per_image.both_correct
        & per_image.grad_cosine.notna()
    ]
    rows = []
    keys = ["replicate", "attack", "epsilon", "source", "target"]
    for key, g in df.groupby(keys):
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "auc": roc_auc(g["grad_cosine"].to_numpy(), g["transferred"].to_numpy()),
                "n_images": len(g),
                "n_transferred": int(g["transferred"].sum()),
            }
        )
    return pd.DataFrame(rows)


def h5_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Seed-twin transfer vs. the cross-architecture pair distribution, per cell.

    Effect size = (twin mean - cross mean) / cross std. With one twin pair per replicate
    this is a controlled demonstration, not a significance test.
    """
    a, b = config.SEED_TWIN_PAIR
    od = off_diagonal(pairs)
    is_twin = od.apply(lambda r: {r.source, r.target} == {a, b}, axis=1)
    is_cross = od.apply(lambda r: not models.shares_architecture(r.source, r.target), axis=1)
    rows = []
    for (rep, attack, eps), idx in od.groupby(["replicate", "attack", "epsilon"]).groups.items():
        twin = od.loc[idx][is_twin.loc[idx]]["transfer_success"]
        cross = od.loc[idx][is_cross.loc[idx]]["transfer_success"]
        rows.append(
            {
                "replicate": rep,
                "attack": attack,
                "epsilon": eps,
                "twin_mean": twin.mean(),
                "twin_a_to_b": twin.iloc[0],
                "twin_b_to_a": twin.iloc[1],
                "cross_mean": cross.mean(),
                "cross_std": cross.std(ddof=1),
                "cross_max": cross.max(),
                "effect_size": (twin.mean() - cross.mean()) / cross.std(ddof=1),
                "twin_above_all_cross": bool(twin.min() > cross.max()),
                "n_cross_pairs": len(cross),
            }
        )
    return pd.DataFrame(rows)
