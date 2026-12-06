"""Run the paper's fixed-size instruction near-duplicate collapse experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments._lexical import distinct_n, self_bleu
from experiments._metrics import METRICS, condition_metrics, file_sha256, load_array, summarize_repeats
from experiments._sampling import balanced_sample_indices, category_index, fill_near_duplicates, select_anchors_by_category

MODEL = "sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
DATASET_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
# Match the MPNet batches used for the paper's near-duplicate selection.
DEFAULT_BATCH_SIZE = 32
LEVELS = (0.0, 0.1, 0.25, 0.5, 0.75)
FIGURE3_CANDIDATE_LIMIT = 500


def read_instructions(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)
    else:
        with path.open(encoding="utf-8") as stream:
            data = pd.DataFrame(json.loads(line) for line in stream if line.strip())
    frame = data[["instruction", "category"]].fillna("").astype(str).rename(columns={"instruction": "text"})
    frame["text"] = frame["text"].str.strip()
    return frame[(frame["text"].str.len() > 0) & (frame["category"].str.len() > 0)].reset_index(drop=True)


def encode_instructions(
    texts: list[str], device: str = "auto", batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    encoder = AutoModel.from_pretrained(MODEL, revision=MODEL_REVISION).eval().to(device)
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=256, return_tensors="pt",
            ).to(device)
            hidden = encoder(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1).float()
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            embeddings.append(vectors.cpu().numpy())
    return normalize(np.vstack(embeddings), axis=1)


def run_collapse(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    sample_size: int = 400,
    repeats: int = 10,
    seed: int = 17,
    candidate_limit: int | None = FIGURE3_CANDIDATE_LIMIT,
    kernel: str = "rbf",
):
    """Return the per-condition values and within-repeat correlations."""
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or len(embeddings) != len(frame) or not np.isfinite(embeddings).all():
        raise ValueError("Expected one finite embedding row per filtered instruction.")
    if repeats < 1 or sample_size < 2:
        raise ValueError("Use at least one repeat and at least two samples.")
    if candidate_limit is not None and candidate_limit < 1:
        raise ValueError("A candidate limit must be positive.")
    points = normalize(embeddings, axis=1)
    indexed = category_index(frame)
    categories = sorted(indexed, key=lambda category: len(indexed[category]), reverse=True)[:8]
    if len(categories) < 2 or sample_size > len(frame):
        raise ValueError("Expected sufficient data from at least two categories.")
    if any(len(indexed[category]) < (sample_size + len(categories) - 1) // len(categories) for category in categories):
        raise ValueError("A category has insufficient examples for balanced initial sampling.")
    limit = len(frame) if candidate_limit is None else candidate_limit

    rng = np.random.default_rng(seed)
    values, selected_indices = [], {}
    for repeat in range(repeats):
        initial = balanced_sample_indices(indexed, categories, sample_size, rng)
        labels = frame.iloc[initial]["category"].tolist()
        for collapse in LEVELS:
            anchors, _, counts = select_anchors_by_category(initial, labels, collapse, rng)
            near, pairs = fill_near_duplicates(
                anchors, counts, frame, points, indexed, set(map(int, initial)), rng, limit,
            )
            subset = np.concatenate((anchors, near))
            if len(subset) < sample_size:
                raise ValueError("Too few retained anchors for the requested collapse level.")
            rng.shuffle(subset)
            exhausted = int(pairs["external_pool_exhausted"].sum()) if len(pairs) else 0
            if exhausted:
                raise ValueError(f"Ran out of unused same-category replacements at collapse {collapse}.")
            cloud = points[subset]
            texts = frame.iloc[subset]["text"].tolist()
            row = {
                "rep": repeat, "rho": collapse, "target_nonredundant_fraction": len(anchors) / sample_size,
                "anchor_count": len(anchors), "near_duplicate_count": len(near),
                "anchor_near_cosine_mean": pairs["anchor_near_cosine"].mean() if len(pairs) else np.nan,
                "random_same_category_cosine_mean": pairs["random_same_category_cosine"].mean() if len(pairs) else np.nan,
                **condition_metrics(cloud, distance="euclidean", kernel=kernel),
                "Distinct1": distinct_n(texts, n=1), "Distinct2": distinct_n(texts, n=2),
                "InvSelfBLEU": 1.0 - self_bleu(texts),
            }
            values.append(row)
            selected_indices[f"rep{repeat}_rho{collapse:g}"] = subset
    results = pd.DataFrame(values)
    metrics = (*METRICS, "Distinct1", "Distinct2", "InvSelfBLEU")
    summary = summarize_repeats(results, "target_nonredundant_fraction", "rep", metrics)
    return results, summary, selected_indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="External Dolly JSONL or instruction/category CSV.")
    parser.add_argument("--embeddings", type=Path, help="External NPY or NPZ (embeddings key), in filtered CSV/JSONL order.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--candidate-limit", type=int, default=FIGURE3_CANDIDATE_LIMIT,
        help="Maximum same-category candidates per replacement (0 searches the whole pool).",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--skip-magarea", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.candidate_limit < 0:
        parser.error("Candidate limit must be nonnegative.")

    frame = read_instructions(args.data)
    embeddings = load_array(args.embeddings) if args.embeddings is not None else encode_instructions(
        frame["text"].tolist(), args.device, args.batch_size,
    )
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        results, summary, indices = run_collapse(
            frame, embeddings, sample_size=args.sample_size, repeats=args.repeats,
            seed=args.seed, candidate_limit=args.candidate_limit or None,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "values.csv", index=False)
    summary.to_csv(args.output / "correlations.csv", index=False)
    np.savez_compressed(args.output / "sample_indices.npz", **indices)
    (args.output / "protocol.json").write_text(json.dumps({
        "data_sha256": file_sha256(args.data),
        "embeddings_sha256": file_sha256(args.embeddings) if args.embeddings is not None else None,
        "model": MODEL, "model_revision": MODEL_REVISION, "paper_data_revision": DATASET_REVISION,
        "sample_size": args.sample_size, "repeats": args.repeats, "seed": args.seed,
        "candidate_limit": args.candidate_limit or None,
        "levels": LEVELS, "distance": "euclidean", "kernel": "rbf", "rbf_gamma": 1,
        "dcscore_temperature": 1,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
