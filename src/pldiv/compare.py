"""Fixed-size subsampling for comparing PLDiv across datasets."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .pldiv import _validated_input, compute_pldiv


def compare_datasets(
    datasets: Mapping,
    *,
    sample_size: int,
    repeats: int = 30,
    seed: int | None = 0,
    distance_matrix: bool = False,
    hom_deg: int | str = 0,
    metric="euclidean",
    max_edge_length: float = np.inf,
) -> dict:
    """Estimate a comparable mean PLDiv at one shared sample size.

    For each named dataset, draw ``repeats`` independent subsets of
    ``sample_size`` observations without replacement within each draw. Use one
    common embedding representation, distance and filtration for all inputs.
    When ``distance_matrix=True``, subset both axes of each distance matrix.

    The returned dictionary uses the input dataset names as keys. Each entry
    contains ``mean``, ``sd`` (sample standard deviation over the draws, zero for
    one draw), and the list of individual ``scores``.
    """
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValueError("datasets must be a nonempty mapping of names to arrays.")
    if isinstance(sample_size, bool) or not isinstance(sample_size, Integral) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer.")
    if isinstance(repeats, bool) or not isinstance(repeats, Integral) or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    arrays = {name: _validated_input(data, distance_matrix) for name, data in datasets.items()}
    for name, points in arrays.items():
        if sample_size > len(points):
            raise ValueError(f"Dataset {name!r} has {len(points)} observations, fewer than sample_size.")
    if not distance_matrix and len({points.shape[1] for points in arrays.values()}) > 1:
        raise ValueError("All embedding datasets must have the same number of features.")

    rng = np.random.default_rng(seed)
    results = {}
    for name, points in arrays.items():
        scores = []
        for _ in range(repeats):
            indices = rng.choice(len(points), size=sample_size, replace=False)
            subset = points[np.ix_(indices, indices)] if distance_matrix else points[indices]
            scores.append(
                compute_pldiv(
                    subset,
                    distance_matrix=distance_matrix,
                    hom_deg=hom_deg,
                    metric=metric,
                    max_edge_length=max_edge_length,
                )
            )
        results[name] = {
            "mean": float(np.mean(scores)),
            "sd": float(np.std(scores, ddof=1)) if repeats > 1 else 0.0,
            "scores": scores,
        }
    return results
