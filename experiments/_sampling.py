"""Seeded samplers from the paper reproduction scripts."""

from collections import defaultdict
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def category_index(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, category in enumerate(frame["category"].astype(str)):
        grouped[category].append(index)
    return {category: np.asarray(indices, dtype=int) for category, indices in grouped.items()}


def balanced_sample_indices(
    category_to_indices: dict[str, np.ndarray],
    categories: Sequence[str],
    total: int,
    rng: np.random.Generator,
) -> np.ndarray:
    categories = list(categories)
    base = total // len(categories)
    remainder = total % len(categories)
    chosen = []
    for offset, category in enumerate(categories):
        count = base + (1 if offset < remainder else 0)
        pool = category_to_indices[category]
        chosen.extend(rng.choice(pool, size=count, replace=count > len(pool)).tolist())
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=int)


def choose_anchor_counts(full_labels: Sequence[str], rho: float) -> dict[str, int]:
    counts = pd.Series(full_labels).value_counts().to_dict()
    raw = {cat: (1.0 - rho) * count for cat, count in counts.items()}
    keep = {cat: int(np.floor(value)) for cat, value in raw.items()}
    target = int(round((1.0 - rho) * len(full_labels)))
    target = max(1, min(len(full_labels), target))
    remainder = target - sum(keep.values())
    if remainder > 0:
        order = sorted(raw, key=lambda c: raw[c] - keep[c], reverse=True)
        for cat in order[:remainder]:
            keep[cat] += 1
    if rho < 1.0:
        for cat, count in counts.items():
            if count > 0 and keep[cat] == 0:
                keep[cat] = 1
    overflow = sum(keep.values()) - target
    if overflow > 0:
        order = sorted(keep, key=lambda c: keep[c], reverse=True)
        for cat in order:
            if overflow == 0:
                break
            removable = keep[cat] - (1 if rho < 1.0 else 0)
            delta = min(removable, overflow)
            keep[cat] -= delta
            overflow -= delta
    return keep


def select_anchors_by_category(
    full_idx: np.ndarray,
    full_labels: Sequence[str],
    rho: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, int], dict[str, int]]:
    counts = pd.Series(full_labels).value_counts().to_dict()
    keep_counts = choose_anchor_counts(full_labels, rho)
    by_cat = defaultdict(list)
    for local_pos, label in enumerate(full_labels):
        by_cat[str(label)].append(int(full_idx[local_pos]))
    anchors = []
    for cat, indices in by_cat.items():
        k = min(keep_counts.get(cat, 0), len(indices))
        if k > 0:
            anchors.extend(rng.choice(indices, size=k, replace=False).tolist())
    rng.shuffle(anchors)
    dup_counts = {cat: counts[cat] - keep_counts.get(cat, 0) for cat in counts}
    return np.asarray(anchors, dtype=int), keep_counts, dup_counts


def nearest_external_same_category(
    source_idx: int,
    category: str,
    cat_to_indices: dict[str, np.ndarray],
    embeddings: np.ndarray,
    exclude: set[int],
    rng: np.random.Generator,
    max_candidates: int,
) -> int:
    candidates = np.asarray([i for i in cat_to_indices[category] if int(i) not in exclude], dtype=int)
    if len(candidates) == 0:
        candidates = np.asarray([i for i in cat_to_indices[category] if int(i) != source_idx], dtype=int)
    if len(candidates) == 0:
        return int(source_idx)
    if len(candidates) > max_candidates:
        candidates = rng.choice(candidates, size=max_candidates, replace=False)
    dists = cdist(embeddings[source_idx : source_idx + 1], embeddings[candidates], metric="euclidean")[0]
    return int(candidates[int(np.argmin(dists))])


def random_same_category_pair(
    source_idx: int,
    category: str,
    cat_to_indices: dict[str, np.ndarray],
    exclude: set[int],
    rng: np.random.Generator,
) -> int:
    candidates = np.asarray([i for i in cat_to_indices[category] if int(i) not in exclude], dtype=int)
    if len(candidates) == 0:
        candidates = np.asarray([i for i in cat_to_indices[category] if int(i) != source_idx], dtype=int)
    if len(candidates) == 0:
        return int(source_idx)
    return int(rng.choice(candidates))


def fill_near_duplicates(
    anchors: np.ndarray,
    dup_counts: dict[str, int],
    df: pd.DataFrame,
    embeddings: np.ndarray,
    cat_to_indices: dict[str, np.ndarray],
    exclude: set[int],
    rng: np.random.Generator,
    max_candidates: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    anchors_by_cat = defaultdict(list)
    for idx in anchors:
        anchors_by_cat[str(df.iloc[int(idx)]["category"])].append(int(idx))

    duplicate_indices = []
    pair_rows = []
    anchor_set = set(int(idx) for idx in anchors)
    initial_exclude = set(exclude)
    for cat, n_dups in dup_counts.items():
        if n_dups <= 0:
            continue
        if len(anchors_by_cat[cat]) == 0:
            continue
        sources = rng.choice(np.asarray(anchors_by_cat[cat], dtype=int), size=n_dups, replace=True)
        for src in sources:
            # Record the existing fallback branch without consuming random draws.
            external_pool_exhausted = all(int(idx) in exclude for idx in cat_to_indices[cat])
            nn = nearest_external_same_category(
                int(src),
                cat,
                cat_to_indices,
                embeddings,
                exclude,
                rng,
                max_candidates,
            )
            rnd = random_same_category_pair(int(src), cat, cat_to_indices, exclude, rng)
            near_is_previously_selected = nn in exclude and nn not in initial_exclude
            duplicate_indices.append(nn)
            exclude.add(nn)
            src_vec = embeddings[int(src)]
            nn_vec = embeddings[nn]
            rnd_vec = embeddings[rnd]
            nn_cos = float(np.dot(src_vec, nn_vec) / (np.linalg.norm(src_vec) * np.linalg.norm(nn_vec) + 1e-12))
            rnd_cos = float(np.dot(src_vec, rnd_vec) / (np.linalg.norm(src_vec) * np.linalg.norm(rnd_vec) + 1e-12))
            pair_rows.append(
                {
                    "category": cat,
                    "anchor_idx": int(src),
                    "near_idx": int(nn),
                    "random_idx": int(rnd),
                    "external_pool_exhausted": bool(external_pool_exhausted),
                    "near_is_retained_anchor": bool(nn in anchor_set),
                    "near_is_initial_set": bool(nn in initial_exclude),
                    "near_is_previously_selected": bool(near_is_previously_selected),
                    "anchor_near_exact_text_match": bool(
                        str(df.iloc[int(src)]["text"]) == str(df.iloc[nn]["text"])
                    ),
                    "anchor_near_cosine": nn_cos,
                    "random_same_category_cosine": rnd_cos,
                    "anchor_near_distance": float(np.linalg.norm(src_vec - nn_vec)),
                    "random_same_category_distance": float(np.linalg.norm(src_vec - rnd_vec)),
                }
            )
    return np.asarray(duplicate_indices, dtype=int), pd.DataFrame(pair_rows)


def balanced_fixed_n_indices(
    labels: np.ndarray,
    selected_classes: list[int],
    fixed_n: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[int, int]]:
    if fixed_n < len(selected_classes):
        raise ValueError("fixed_n must be at least the number of selected classes.")
    base, remainder = divmod(fixed_n, len(selected_classes))
    bonus = set(rng.choice(selected_classes, size=remainder, replace=False).tolist()) if remainder else set()
    chunks: list[np.ndarray] = []
    counts: dict[int, int] = {}
    for cls in selected_classes:
        count = base + int(cls in bonus)
        available = np.flatnonzero(labels == cls)
        if count > len(available):
            raise ValueError(
                f"Class {cls} has {len(available)} examples, fewer than requested {count}. "
                "Reduce --fixed_n."
            )
        chosen = rng.choice(available, size=count, replace=False)
        chunks.append(chosen)
        counts[int(cls)] = int(count)
    merged = np.concatenate(chunks)
    rng.shuffle(merged)
    if len(merged) != fixed_n:
        raise AssertionError(f"Expected fixed N={fixed_n}, obtained {len(merged)}")
    return merged, counts
