"""Vietoris-Rips PLDiv implementation."""

from collections.abc import Callable
from numbers import Integral

import gudhi as gd
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.integrate import trapezoid
from scipy.spatial.distance import pdist, squareform


def _validated_input(data, distance_matrix: bool) -> np.ndarray:
    values = np.asarray(data)
    if values.dtype not in (np.float32, np.float64):
        values = np.asarray(data, dtype=float)
    if distance_matrix and (values.ndim != 2 or values.shape[0] != values.shape[1]):
        raise ValueError(f"Expected a square distance matrix, got shape {values.shape}.")
    if values.ndim != 2:
        raise ValueError(f"Expected a two-dimensional point cloud, got shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Input contains non-finite values.")
    if distance_matrix:
        values = values.astype(float, copy=False)
        if np.any(values < -1e-9):
            raise ValueError("Distance matrix contains negative entries.")
        values = np.maximum((values + values.T) / 2.0, 0.0)
        np.fill_diagonal(values, 0.0)
    return values


def _validate_edge_limit(max_edge_length: float) -> None:
    if np.isnan(max_edge_length) or max_edge_length < 0:
        raise ValueError("max_edge_length must be nonnegative.")


def _closed_form_h0_lifetimes(
    values: np.ndarray,
    *,
    distance_matrix: bool,
    max_edge_length: float,
    metric: str | Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    """Return finite H0 lifetimes using single-linkage merge distances."""
    if len(values) <= 1:
        return np.empty(0)
    condensed = squareform(values, checks=False) if distance_matrix else pdist(values, metric=metric)
    if not np.isfinite(condensed).all() or np.any(condensed < 0):
        raise ValueError("Pairwise distances must be finite and nonnegative.")

    # In zero-dimensional Vietoris--Rips persistence, all births are zero.
    # Single-linkage merge distances give the finite death times.
    deaths = linkage(condensed, method="single")[:, 2]
    keep = np.isfinite(deaths) & (deaths <= float(max_edge_length))
    return np.sort(deaths[keep])


def _landscape_area(diagrams, num_steps: int, shared_grid: bool, plot: bool) -> float:
    if not diagrams:
        return 0.0
    if shared_grid:
        start = min(intervals[:, 0].min() for intervals in diagrams.values())
        stop = max(intervals[:, 1].max() for intervals in diagrams.values())

    total = 0.0
    for degree, intervals in diagrams.items():
        if not shared_grid:
            start, stop = intervals[:, 0].min(), intervals[:, 1].max()
        grid = np.linspace(start, stop, num_steps)
        rising = grid - intervals[:, :1]
        falling = intervals[:, 1:] - grid
        tents = np.maximum(0.0, np.minimum(rising, falling))
        # Ranking the tent heights produces the landscape layers. The sum
        # is unchanged by this ranking, so only the plot needs sorted layers.
        total += float(trapezoid(tents.sum(axis=0), x=grid))
        if plot:
            try:
                import matplotlib.pyplot as plt
                from persim.landscapes import PersLandscapeApprox, plot_landscape_simple
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError("persim is required for landscape plotting.") from exc
            landscape = PersLandscapeApprox(
                start=start,
                stop=stop,
                num_steps=num_steps,
                hom_deg=degree,
                values=np.sort(tents, axis=0)[::-1],
            )
            _, ax = plt.subplots()
            plot_landscape_simple(
                landscape, num_steps=num_steps, title=f"H{degree} persistence landscape", ax=ax
            )
    return total


def compute_pldiv(
    data,
    distance_matrix: bool = False,
    hom_deg: int | str = 0,
    pooled_mode: str = "resample",
    *,
    closed_form: bool = True,
    num_steps: int = 500,
    plot: bool = False,
    max_edge_length: float = np.inf,
    max_dimension: int = 1,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "euclidean",
) -> float:
    """Compute persistence-landscape diversity.

    Parameters
    ----------
    data:
        Point cloud of shape ``(n_points, dim)`` or a precomputed distance
        matrix when ``distance_matrix=True``.
    distance_matrix:
        Whether ``data`` should be interpreted as pairwise distances.
    hom_deg:
        Homology degree to compute: ``0``, ``1``, or ``"both"``.
    pooled_mode:
        Grid for approximate integration with ``hom_deg="both"``.
        ``"resample"`` uses one shared grid. ``"add"`` integrates each degree
        on its own grid and adds the areas.
    closed_form:
        If true, compute ``0.25 * sum((death - birth)^2)`` from persistence
        intervals. If false, approximate the persistence landscape integral.
    num_steps:
        Number of landscape grid steps when ``closed_form=False``.
    plot:
        Plot persistence landscapes when ``closed_form=False``. This requires
        the optional ``persim`` dependency.
    max_edge_length:
        Maximum Rips edge length. The default covers the full filtration.
        Intervals with infinite death contribute no area.
    max_dimension:
        Maximum simplex-tree dimension. H1 uses at least dimension two so
        triangles can fill loops.
    metric:
        Pairwise metric used when ``distance_matrix=False``. Examples include
        ``"euclidean"`` and ``"cosine"``. It is ignored for a precomputed
        distance matrix.
    """

    if hom_deg not in (0, 1, "both"):
        raise ValueError("hom_deg must be 0, 1, or 'both'.")
    if not isinstance(max_dimension, Integral) or max_dimension < 1:
        raise ValueError("max_dimension must be a positive integer.")
    if hom_deg in (1, "both"):
        max_dimension = max(2, max_dimension)
    _validate_edge_limit(max_edge_length)
    if not closed_form and num_steps < 2:
        raise ValueError("num_steps must be at least 2 for landscape integration.")
    if not closed_form and hom_deg == "both" and pooled_mode not in ("resample", "add"):
        raise ValueError("pooled_mode must be 'resample' or 'add'.")
    values = _validated_input(data, distance_matrix)
    if len(values) <= 1:
        return 0.0

    if closed_form and hom_deg == 0:
        lifetimes = _closed_form_h0_lifetimes(
            values,
            distance_matrix=distance_matrix,
            max_edge_length=max_edge_length,
            metric=metric,
        )
        return float(0.25 * np.sum(lifetimes**2))

    if distance_matrix:
        rips_complex = gd.RipsComplex(distance_matrix=values, max_edge_length=max_edge_length)
    elif metric != "euclidean":
        distances = squareform(pdist(values, metric=metric))
        if not np.isfinite(distances).all() or np.any(distances < 0):
            raise ValueError("Pairwise distances must be finite and nonnegative.")
        rips_complex = gd.RipsComplex(distance_matrix=distances, max_edge_length=max_edge_length)
    else:
        rips_complex = gd.RipsComplex(points=values, max_edge_length=max_edge_length)

    simplex_tree = rips_complex.create_simplex_tree(max_dimension=max_dimension)
    simplex_tree.compute_persistence()

    degrees = (0, 1) if hom_deg == "both" else (int(hom_deg),)
    diagrams = {}
    for degree in degrees:
        intervals = simplex_tree.persistence_intervals_in_dimension(degree)
        intervals = intervals[np.isfinite(intervals[:, 1]) & (intervals[:, 1] > intervals[:, 0])]
        if len(intervals):
            diagrams[degree] = intervals

    if closed_form:
        return float(sum(0.25 * np.sum((dgm[:, 1] - dgm[:, 0]) ** 2) for dgm in diagrams.values()))
    shared_grid = hom_deg == "both" and pooled_mode == "resample"
    return _landscape_area(diagrams, num_steps, shared_grid, plot)
