"""Context-bootstrap aggregation for the paper text experiment."""

import hashlib
from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

EPS = 1e-12


def stable_seed(*parts: Any, base_seed: int = 0) -> int:
    payload = "\x1f".join(str(part) for part in (base_seed, *parts))
    digest = hashlib.sha256(payload.encode("utf-8", errors="replace")).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % (2**32 - 1)


def safe_correlations(x: Iterable[float], y: Iterable[float]) -> tuple[float, float, int]:
    x_values = np.asarray(list(x), dtype=np.float64)
    y_values = np.asarray(list(y), dtype=np.float64)
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    n_valid = int(np.sum(valid))
    if n_valid < 3 or np.std(x_values[valid]) <= EPS or np.std(y_values[valid]) <= EPS:
        return float("nan"), float("nan"), n_valid
    return (
        float(pearsonr(x_values[valid], y_values[valid]).statistic),
        float(spearmanr(x_values[valid], y_values[valid]).statistic),
        n_valid,
    )


def cluster_bootstrap_correlation(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    repeats: int,
    seed: int,
) -> dict[str, float]:
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    group_values = np.asarray(groups).astype(str)
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[valid]
    y_values = y_values[valid]
    group_values = group_values[valid]
    unique_groups = np.unique(group_values)
    if len(unique_groups) < 3 or repeats <= 0:
        return {
            "pearson_ci95_low": float("nan"),
            "pearson_ci95_high": float("nan"),
            "spearman_ci95_low": float("nan"),
            "spearman_ci95_high": float("nan"),
            "bootstrap_repeats_valid": 0.0,
        }
    index_by_group = {group: np.flatnonzero(group_values == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    pearsons: list[float] = []
    spearmans: list[float] = []
    for _ in range(int(repeats)):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([index_by_group[group] for group in sampled_groups])
        pearson, spearman, _n = safe_correlations(x_values[indices], y_values[indices])
        if np.isfinite(pearson):
            pearsons.append(pearson)
        if np.isfinite(spearman):
            spearmans.append(spearman)
    return {
        "pearson_ci95_low": float(np.quantile(pearsons, 0.025)) if pearsons else float("nan"),
        "pearson_ci95_high": float(np.quantile(pearsons, 0.975)) if pearsons else float("nan"),
        "spearman_ci95_low": float(np.quantile(spearmans, 0.025)) if spearmans else float("nan"),
        "spearman_ci95_high": float(np.quantile(spearmans, 0.975)) if spearmans else float("nan"),
        "bootstrap_repeats_valid": float(min(len(pearsons), len(spearmans))),
    }


def _mean_encoder_correlation(scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    target = target - target.mean()
    scores = scores - scores.mean(axis=-1, keepdims=True)
    target_norm = np.linalg.norm(target)
    score_norms = np.linalg.norm(scores, axis=-1)
    threshold = np.sqrt(len(target)) * EPS
    valid = (score_norms > threshold) & (target_norm > threshold)
    coefficients = np.divide(
        np.sum(scores * target, axis=-1), score_norms * target_norm,
        out=np.zeros_like(score_norms), where=valid,
    )
    counts = valid.sum(axis=0)
    return np.divide(
        coefficients.sum(axis=0), counts,
        out=np.full(counts.shape, np.nan), where=counts > 0,
    )


def paired_encoder_bootstrap(
    scores: np.ndarray, target: np.ndarray, row_counts: np.ndarray,
) -> np.ndarray:
    """Return macro draws of Pearson and Spearman for [encoder, metric, row] scores."""
    draws = np.full((len(row_counts), scores.shape[1], 2), np.nan)
    positions = np.arange(len(target))
    for repeat, counts in enumerate(row_counts):
        rows = np.repeat(positions, counts)
        if len(rows) < 3:
            continue
        x, y = scores[..., rows], target[rows]
        draws[repeat, :, 0] = _mean_encoder_correlation(x, y)
        draws[repeat, :, 1] = _mean_encoder_correlation(rankdata(x, axis=-1), rankdata(y))
    return draws
