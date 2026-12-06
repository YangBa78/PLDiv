"""Score decTest response sets using the final Figure 2 Pearson/Spearman protocol."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments._metrics import METRICS, condition_metrics, file_sha256
from experiments._text_stats import cluster_bootstrap_correlation, safe_correlations, stable_seed

MODELS = {
    "sentence-transformers/bert-large-nli-stsb-mean-tokens": ("4088dbef2070e7bf5a18e9881698709d2b6f4050", 64),
    "sentence-transformers/all-MiniLM-L12-v2": ("a50ef00143b4d5391434df20ae11632588ac25be", 128),
    "sentence-transformers/all-mpnet-base-v2": ("e8c3b32edf5434bc2275fc9bab85f82640a19130", 64),
    "Qwen/Qwen3-Embedding-4B": ("5cf2132abc99cad020ac570b19d031efec650f2b", 32),
    "Qwen/Qwen3-Embedding-8B": ("1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", 8),
}
RESPONSE_COLUMNS = [f"resp_{i}" for i in range(10)]
TASKS = ("prompt", "resp", "story")


def read_benchmark(root: Path) -> dict[tuple[str, str], tuple[Path, pd.DataFrame]]:
    files = {}
    for target, split in [("temperature", "1000_no_hds"), ("ABS-HDS", "200_with_hds")]:
        for task in TASKS:
            path = root / f"dec_test_{split}_{task}_gen.csv"
            files[(task, target)] = (path, pd.read_csv(path, dtype={"sample_id": str}))
    return files


def benchmark_context_ids(files) -> dict[tuple[str, str], np.ndarray]:
    """Number exact context strings in sorted order across both targets of each task."""
    contexts = {key: frame["context"].fillna("").to_numpy(dtype=str) for key, (_, frame) in files.items()}
    ids = {}
    for task in TASKS:
        keys = [key for key in contexts if key[0] == task]
        universe = np.unique(np.concatenate([contexts[key] for key in keys]))
        for key in keys:
            ids[key] = np.searchsorted(universe, contexts[key])
    return ids


def response_matrix(frame: pd.DataFrame) -> np.ndarray:
    return frame[RESPONSE_COLUMNS].fillna("").astype(str).to_numpy()


def load_cached_embeddings(path: Path, frame: pd.DataFrame, *, trust_unlabeled_cache: bool) -> np.ndarray:
    with np.load(path, allow_pickle=False) as cache:
        try:
            ids = cache["sample_ids"].astype(str)
        except (KeyError, ValueError):
            if not trust_unlabeled_cache:
                raise ValueError(
                    f"{path.name} needs a non-pickled sample_ids array matching its CSV. "
                    "For a known legacy cache use --trust-unlabeled-cache."
                ) from None
        else:
            if not np.array_equal(ids, frame["sample_id"].astype(str).to_numpy()):
                raise ValueError(f"Cache row IDs do not match its input CSV: {path.name}")
        if "columns" in cache.files and cache["columns"].tolist() != RESPONSE_COLUMNS:
            raise ValueError(f"Unexpected response order in {path.name}.")
        return np.asarray(cache["embeddings"])


def create_embeddings(model: str, files, device: str, batch_size: int):
    import torch
    from sentence_transformers import SentenceTransformer, models

    revision, paper_batch = MODELS[model]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    encoder = SentenceTransformer(model, revision=revision, device=device, model_kwargs={"dtype": dtype})
    encoder.max_seq_length = 256
    is_qwen = model.startswith("Qwen/")
    if is_qwen:
        encoder[1] = models.Pooling(encoder.get_sentence_embedding_dimension(), pooling_mode="lasttoken")
    # Encode identical response strings once across splits and tasks.
    matrices = {path.stem: response_matrix(frame) for path, frame in files.values()}
    unique = np.unique(np.concatenate([matrix.ravel() for matrix in matrices.values()]))
    # Keep the same input blocks used to construct the paper's Qwen batches.
    block_size = 512 if is_qwen else len(unique)
    vectors = np.concatenate([
        np.asarray(encoder.encode(
            unique[start:start + block_size].tolist(), batch_size=batch_size or paper_batch,
            normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True,
        ), dtype=np.float32)
        for start in range(0, len(unique), block_size)
    ])
    return {stem: vectors[np.searchsorted(unique, texts)] for stem, texts in matrices.items()}


def score_responses(files, embeddings_by_stem: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return per-set metric values for one encoder."""
    records = []
    context_ids = benchmark_context_ids(files)
    for (task, target), (path, frame) in files.items():
        matrices = embeddings_by_stem[path.stem]
        texts = response_matrix(frame)
        if matrices.ndim != 3 or matrices.shape[:2] != texts.shape:
            raise ValueError(f"Embeddings and response-set dimensions disagree for {path.name}.")
        target_column = "label_value" if target == "temperature" else "metric_abs_hds_mean"
        targets = pd.to_numeric(frame[target_column], errors="raise").to_numpy(dtype=float)
        for index, (response_set, points) in enumerate(zip(texts, matrices)):
            # Keep the first response of each exact string within this set.
            first = {}
            for i, response in enumerate(response_set):
                first.setdefault(response, i)
            selected = points[list(first.values())]
            records.append({
                "task": task, "target_name": target, "target": targets[index],
                "source_file": path.name, "row_index": index, "sample_id": frame["sample_id"].iloc[index],
                "context_id": context_ids[(task, target)][index],
                "n_unique_responses": len(first),
                **condition_metrics(selected, distance="euclidean", kernel="rbf"),
            })

    return pd.DataFrame(records)


def summarize(frame: pd.DataFrame, model: str, bootstrap: int) -> pd.DataFrame:
    rows = []
    for (task, target), group in frame.groupby(["task", "target_name"], sort=False):
        target_name = "label_value" if target == "temperature" else "metric_abs_hds_mean"
        for metric in METRICS:
            x, y = group[metric].to_numpy(float), group["target"].to_numpy(float)
            pearson, spearman, count = safe_correlations(x, y)
            seed = stable_seed(model, f"{task}_gen", target_name, metric, base_seed=20260829)
            rows.append({
                "model": model, "task": task, "target_name": target, "metric": metric,
                "pearson_mean": pearson, "spearman_mean": spearman, "n_conditions": count,
                **cluster_bootstrap_correlation(x, y, group["sample_id"].to_numpy(), repeats=bootstrap, seed=seed),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with the six original decTest CSVs.")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Directory with six external NPZ files named like the CSV stems.")
    parser.add_argument("--trust-unlabeled-cache", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=0, help="Override the paper encoder's batch size.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 0 or args.batch_size < 0:
        parser.error("Bootstrap and batch size must be nonnegative.")

    files = read_benchmark(args.data)
    inputs = {}
    if args.cache_dir is None:
        embeddings = create_embeddings(args.model, files, args.device, args.batch_size)
    else:
        embeddings = {}
        for path, frame in files.values():
            cache = args.cache_dir / (path.stem + ".npz")
            embeddings[path.stem] = load_cached_embeddings(
                cache, frame, trust_unlabeled_cache=args.trust_unlabeled_cache,
            )
            inputs[cache.name] = file_sha256(cache)
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        values = score_responses(files, embeddings)
        summary = summarize(values, args.model, args.bootstrap)
    args.output.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.output / "values.csv", index=False)
    summary.to_csv(args.output / "correlations.csv", index=False)
    (args.output / "protocol.json").write_text(json.dumps({
        "data_sha256": {path.name: file_sha256(path) for path, _ in files.values()},
        "embedding_cache_sha256": inputs,
        "model": args.model, "model_revision": MODELS[args.model][0],
        "bootstraps": args.bootstrap, "max_length": 256, "distance": "euclidean", "kernel": "rbf",
        "rbf_gamma": 1, "dcscore_temperature": 1,
        "deduplication": "exact response strings within each set",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
