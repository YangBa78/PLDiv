"""Shared scoring and correlation helpers for the paper experiments."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import normalize
from vendi_score import vendi

from pldiv import compute_pldiv

METRICS = ("PLDiv", "Vendi", "DCScore", "AvgPairDist", "MeanNNDistance")


def load_array(path: Path, key: str = "embeddings") -> np.ndarray:
    """Load a numerical array without unpickling metadata."""
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as archive:
        return np.asarray(archive[key])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_cloud(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("Expected a finite n-by-d feature matrix.")
    if np.any(np.linalg.norm(points, axis=1) == 0):
        raise ValueError("Study metrics require nonzero feature rows.")
    return normalize(points, axis=1)


def geometry(distances: np.ndarray) -> dict[str, float]:
    n = len(distances)
    if n <= 1:
        return {"AvgPairDist": 0.0, "MeanNNDistance": 0.0}
    masked = distances.copy()
    np.fill_diagonal(masked, np.inf)
    return {
        "AvgPairDist": float(distances[np.triu_indices(n, 1)].mean()),
        "MeanNNDistance": float(masked.min(axis=1).mean()),
    }


def condition_metrics(points: np.ndarray, *, distance: str, kernel: str) -> dict[str, float]:
    import torch

    points = normalize_cloud(points)
    distances = cdist(points, points, metric=distance)
    np.fill_diagonal(distances, 0.0)
    exact_h0 = compute_pldiv(distances, distance_matrix=True, hom_deg=0)
    if kernel == "cosine":
        similarities = points @ points.T
        # Preserve the paper image pipeline's primal/dual choice.
        vendi_value = vendi.score_X(points, normalize=True) if points.shape[0] < points.shape[1] else vendi.score_dual(points, normalize=True)
    elif kernel == "rbf":
        similarities = rbf_kernel(points, gamma=1.0)
        similarities = (similarities + similarities.T) / 2
        vendi_value = vendi.score_K(similarities)
    else:
        raise ValueError(f"Unsupported kernel {kernel!r}.")
    probabilities = torch.from_numpy(np.asarray(similarities, dtype=np.float32)).softmax(dim=-1)
    return {
        "PLDiv": float(exact_h0),
        "Vendi": float(vendi_value),
        "DCScore": float(torch.diag(probabilities).sum().item()),
        **geometry(distances),
    }


def correlations(scores: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(scores) & np.isfinite(target)
    x, y = np.asarray(scores)[valid], np.asarray(target)[valid]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan
    return float(pearsonr(x, y).statistic), float(spearmanr(x, y).statistic)


def summarize_repeats(frame: pd.DataFrame, target: str, trial: str, metrics=METRICS) -> pd.DataFrame:
    rows = []
    groups = [group for _, group in frame.groupby(trial, sort=True)]
    for name in metrics:
        results = np.asarray([
            correlations(group[name].to_numpy(float), group[target].to_numpy(float))
            for group in groups
        ])
        valid = results[np.isfinite(results).all(axis=1)]
        means = valid.mean(axis=0) if len(valid) else [np.nan, np.nan]
        deviations = valid.std(axis=0, ddof=1) if len(valid) > 1 else [np.nan, np.nan]
        rows.append({
            "metric": name, "pearson_mean": means[0], "pearson_sd": deviations[0],
            "spearman_mean": means[1], "spearman_sd": deviations[1],
            "n_repeats": len(valid), "n_conditions": len(frame),
        })
    return pd.DataFrame(rows)
