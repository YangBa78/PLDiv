"""Approximate H0 PLDiv using a union k-nearest-neighbor graph."""

from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize

from .pldiv import _validated_input


def _symmetrize_knn_graph(directed):
    """Symmetrize the neighbor graph, preserving explicitly stored zero edges."""
    np.maximum(directed.data, 0.0, out=directed.data)
    graph = directed.maximum(directed.T).tocsr()
    zero_mask = directed.data == 0
    if not np.any(zero_mask):
        return graph

    directed = directed.tocoo()
    zero_rows, zero_columns = directed.row[zero_mask], directed.col[zero_mask]
    graph = graph.tocoo()
    rows = np.concatenate((graph.row, zero_rows, zero_columns))
    columns = np.concatenate((graph.col, zero_columns, zero_rows))
    weights = np.append(graph.data, np.zeros(2 * len(zero_rows), dtype=graph.dtype))
    return csr_matrix((weights, (rows, columns)), shape=graph.shape)


def compute_pldiv_sparse_from_embeddings(
    embeddings,
    k=20,
    metric="cosine",
    n_jobs=1,
    return_info=False,
):
    """Estimate H0 PLDiv from the symmetrized kNN graph of embeddings.

    Embeddings are L2-normalized row by row. Identical normalized rows are merged
    before neighbor selection, so duplicates do not consume neighbor slots.
    The effective neighbor count is at most the number of unique rows minus
    one. For Euclidean distances, apply the same normalization when comparing
    with ``compute_pldiv``.

    A disconnected graph yields a minimum spanning forest score that omits
    distances between components. Set ``return_info=True`` to receive both the
    score and diagnostics, including ``components``, ``effective_k``, and the point
    counts before and after deduplication.
    """
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
        raise ValueError("k must be a positive integer.")
    points = _validated_input(embeddings, distance_matrix=False)
    if points.shape[1] == 0:
        raise ValueError("Expected embeddings with at least one feature.")
    input_points = len(points)
    if input_points:
        points = normalize(points, axis=1)
        # A canonical order also keeps neighbor tie-breaking stable when a
        # duplicate is inserted before the first occurrence.
        points = np.unique(points, axis=0)
    unique_points = len(points)
    effective_k = min(int(k), max(0, unique_points - 1))
    if effective_k:
        directed = kneighbors_graph(
            points,
            n_neighbors=effective_k,
            mode="distance",
            metric=metric,
            include_self=False,
            n_jobs=n_jobs,
        ).tocsr()
        graph = _symmetrize_knn_graph(directed)
    else:
        graph = csr_matrix((unique_points, unique_points))

    tree = minimum_spanning_tree(graph, overwrite=False)
    score = float(0.25 * np.sum(tree.data ** 2))
    if return_info:
        components = connected_components(graph, directed=False, return_labels=False)
        return score, {
            "k": int(k),
            "effective_k": effective_k,
            "metric": metric,
            "input_points": input_points,
            "unique_points": unique_points,
            "graph_edges": int(graph.nnz),
            # SciPy omits zero-weight edges from the returned sparse tree.
            "mst_edges": unique_points - int(components),
            "components": int(components),
        }
    return score
