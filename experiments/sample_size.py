"""Reproduce the paper's fixed-budget Gaussian-mixture and Dolly-15K comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import t
from threadpoolctl import threadpool_limits

from pldiv import compute_pldiv


SYNTHETIC_SIZES = (128, 256, 512, 1024, 2048, 4096)
DOLLY_SIZES = (400, 800, 1600, 3200)
GEOMETRY_METRICS = ("PLDiv", "APD", "MNN")
FIXED_METRICS = (*GEOMETRY_METRICS, "Vendi", "DCScore")
DOLLY_CATEGORIES = (
    "brainstorming", "classification", "closed_qa", "creative_writing",
    "general_qa", "information_extraction", "open_qa", "summarization",
)


def _rng(seed: int, *parts: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *parts]))


def _normalize(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("Embeddings must be a finite two-dimensional array.")
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("The paper protocol requires nonzero embeddings.")
    return points / norms


def gaussian_mixture(rng: np.random.Generator, count: int, components: int) -> np.ndarray:
    centers = np.eye(components) - np.ones((components, components)) / components
    centers *= np.sqrt(components / (components - 1))
    centers = np.pad(centers, ((0, 0), (0, 16 - components)))
    assignments = rng.integers(0, components, size=count)
    noise = rng.normal(0.0, 0.06, size=(count, 16))
    return _normalize(centers[assignments] + noise)


def load_dolly(path: Path | None, data: Path | None = None) -> dict[str, np.ndarray]:
    if path is None:
        if data is None:
            raise ValueError("Supply --dolly-data or --embeddings for the Dolly experiment.")
        from experiments.run_instruction import encode_instructions, read_instructions

        frame = read_instructions(data)
        embeddings = encode_instructions(frame["text"].tolist())
        categories = frame["category"].to_numpy(dtype=str)
    else:
        with np.load(path, allow_pickle=False) as archive:
            embeddings = archive["embeddings"]
            if data is None and "categories" not in archive:
                raise ValueError("Supply --dolly-data when the embedding archive has no categories array.")
            categories = archive["categories"].astype(str) if data is None else None
        if data is not None:
            with data.open(encoding="utf-8") as stream:
                rows = (json.loads(line) for line in stream if line.strip())
                categories = np.array([
                    row["category"] for row in rows if str(row["instruction"]).strip()
                ], dtype=str)

    embeddings = _normalize(embeddings)
    if categories.shape != (len(embeddings),):
        raise ValueError("Supply one Dolly category for each embedding row in the original source order.")
    if tuple(sorted(np.unique(categories))) != DOLLY_CATEGORIES:
        raise ValueError("The Dolly embedding pool must cover all eight original categories.")
    restricted = np.isin(categories, ["open_qa", "general_qa"])
    return {"2_categories": embeddings[restricted], "8_categories": embeddings}


def _geometry(distances: np.ndarray) -> dict[str, float]:
    nearest = distances.copy()
    np.fill_diagonal(nearest, np.inf)
    n = len(distances)
    return {
        "PLDiv": compute_pldiv(distances, distance_matrix=True),
        "APD": float(distances.sum() / (n * (n - 1))),
        "MNN": float(nearest.min(axis=1).mean()),
    }


def _fixed_budget_scores(distances: np.ndarray) -> dict[str, float]:
    scores = _geometry(distances)
    similarity = np.exp(-distances**2)
    eigenvalues = eigvalsh(similarity / len(distances), check_finite=False)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    eigenvalues /= eigenvalues.sum()
    positive = eigenvalues[eigenvalues > 0]
    scores["Vendi"] = float(np.exp(-np.dot(positive, np.log(positive))))
    scores["DCScore"] = float(np.trace(softmax(similarity, axis=1)))

    return scores


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    synthetic = args.dataset == "synthetic"
    sizes = SYNTHETIC_SIZES if synthetic else DOLLY_SIZES
    if not 2 <= args.sample_size <= min(sizes) or args.draws < 1 or args.trials < 2:
        raise ValueError("Use a sample size of at least two, one or more draws, and at least two trials.")
    if not synthetic:
        pools = load_dolly(args.embeddings, args.dolly_data)
        if min(map(len, pools.values())) < max(sizes):
            raise ValueError(f"Each Dolly sampling pool must contain at least {max(sizes)} rows.")

    fixed_metrics = GEOMETRY_METRICS if args.geometry_only else FIXED_METRICS
    score_subset = _geometry if args.geometry_only else _fixed_budget_scores
    groups = ("2_components", "8_components") if synthetic else tuple(pools)
    values: dict[tuple[str, int, str, str], list[float]] = {}

    for group_index, group in enumerate(groups):
        for trial in range(args.trials):
            if synthetic:
                components = (2, 8)[group_index]
                points = gaussian_mixture(_rng(args.seed, 1, components, trial), max(sizes), components)
            else:
                order = _rng(args.seed, 2, group_index, trial).permutation(len(pools[group]))
                points = pools[group][order[:max(sizes)]]
            pairwise = cdist(points, points)
            np.fill_diagonal(pairwise, 0.0)
            for size in sizes:
                distances = pairwise[:size, :size]
                full = _geometry(distances)
                for name, score in full.items():
                    values.setdefault((group, size, "full", name), []).append(score)

                if size == args.sample_size:
                    subset_scores = [score_subset(distances)]
                else:
                    rng = _rng(args.seed, 10 if synthetic else 20, group_index, trial, size)
                    subset_scores = []
                    for _ in range(args.draws):
                        indices = rng.choice(size, args.sample_size, replace=False)
                        subset_scores.append(score_subset(distances[np.ix_(indices, indices)]))
                for name in fixed_metrics:
                    mean = float(np.mean([scores[name] for scores in subset_scores]))
                    values.setdefault((group, size, "fixed", name), []).append(mean)

    output = []
    t_multiplier = t.ppf(0.975, args.trials - 1) / np.sqrt(args.trials)
    for (group, size, mode, name), scores in sorted(values.items()):
        mean = float(np.mean(scores))
        sd = float(np.std(scores, ddof=1))
        half_width = float(t_multiplier * sd)
        output.append({
            "group": group, "dataset_size": size, "mode": mode, "metric": name,
            "scored_size": args.sample_size if mode == "fixed" else size,
            "mean": mean, "sd_between_parents": sd, "ci95_low": mean - half_width,
            "ci95_high": mean + half_width, "ci95_half_width": half_width,
            "trials": args.trials, "draws": args.draws if mode == "fixed" else 1,
            "seed": args.seed,
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "dolly"), required=True)
    parser.add_argument("--embeddings", type=Path, help="Optional NPZ of precomputed Dolly embeddings in source order.")
    parser.add_argument("--dolly-data", type=Path, help="Original Dolly JSONL.")
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--draws", type=int, default=30)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--geometry-only", action="store_true", help="Compute only PLDiv, APD, and MNN.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        rows = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
