"""Build the paper's trajectory intervention from prepared trace pairs."""

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import floyd_warshall


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
COLLAPSE_RATIOS = (0.0, 0.25, 0.5, 0.75, 1.0)
MATH_TOKEN_PATTERN = re.compile(
    r"\\[A-Za-z]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*"
    r"|<=|>=|!=|==|:=|=>|->|<-|\*\*|//|[^\s]"
)


@dataclass(frozen=True)
class Pair:
    problem: str
    question: str
    anchor: tuple[str, ...]
    branch: tuple[str, ...]
    replacements: tuple[str, ...]


def clean_steps(values: list[str]) -> tuple[str, ...]:
    if not isinstance(values, list) or not all(isinstance(text, str) for text in values):
        raise ValueError("The steps and replacements fields must be lists of strings.")
    steps = tuple(" ".join(text.split()) for text in values)
    if not all(steps):
        raise ValueError("Remove empty steps before aligning traces and replacements.")
    return steps


def load_pairs(path: Path) -> list[Pair]:
    pairs = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                problem = str(record["problem"])
                question = str(record.get("question", problem))
                anchor = clean_steps(record["anchor_steps"])
                branch = clean_steps(record["branch_steps"])
                replacements = clean_steps(record["branch_replacements"])
                if not problem.strip() or len(anchor) < 2 or len(branch) < 2:
                    raise ValueError("Each problem needs two traces with at least two steps each.")
                if len(replacements) != len(branch):
                    raise ValueError("Provide one validated paraphrase for each branch step.")
                for index, replacement in enumerate(replacements):
                    aligned = round(index * (len(anchor) - 1) / (len(branch) - 1))
                    if replacement in (anchor[aligned], branch[index]):
                        raise ValueError("Each replacement must differ from both original texts.")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            pairs.append(Pair(problem, question, anchor, branch, replacements))
    if not pairs or len({pair.problem for pair in pairs}) != len(pairs):
        raise ValueError("Supply a unique problem identifier for every trace pair.")
    return pairs


class SentenceEncoder:
    def __init__(self, args):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers for the traces command.") from exc
        revision = args.revision
        if revision is None and args.model == MODEL_NAME:
            revision = MODEL_REVISION
        model_options = {}
        if args.dtype == "float16":
            import torch

            model_options["model_kwargs"] = {"torch_dtype": torch.float16}
        self.model = SentenceTransformer(
            args.model, revision=revision, device=args.device,
            local_files_only=args.local_files_only, **model_options,
        )
        self.model.max_seq_length = 256
        self.vectors: dict[str, np.ndarray] = {}

    def cache(self, texts: tuple[str, ...]) -> None:
        missing = list(dict.fromkeys(text for text in texts if text not in self.vectors))
        if missing:
            embeddings = self.model.encode(
                missing, batch_size=128, show_progress_bar=False, normalize_embeddings=True
            )
            self.vectors.update(zip(missing, np.asarray(embeddings, dtype=np.float32)))


def trajectory_distances(pair: Pair, effective: tuple[str, ...], vectors: dict[str, np.ndarray]) -> np.ndarray:
    """Use unit-weight chain edges and embedding cosine cross-edges."""
    n_anchor = len(pair.anchor)
    n_branch = len(pair.branch)
    end = 1 + n_anchor + n_branch
    graph = np.full((end + 1, end + 1), np.inf)
    np.fill_diagonal(graph, 0.0)
    for chain in (range(1, 1 + n_anchor), range(1 + n_anchor, end)):
        nodes = [0, *chain, end]
        graph[nodes[:-1], nodes[1:]] = 1.0
        graph[nodes[1:], nodes[:-1]] = 1.0
    for branch_idx, text in enumerate(effective):
        anchor_idx = round(branch_idx * (n_anchor - 1) / (n_branch - 1))
        anchor_vector = vectors[pair.anchor[anchor_idx]].astype(np.float64)
        similarity = float(np.clip(np.dot(anchor_vector, vectors[text]), -1, 1))
        weight = max(1e-6, 1.0 - similarity)
        left, right = 1 + anchor_idx, 1 + n_anchor + branch_idx
        graph[left, right] = graph[right, left] = weight
    return np.asarray(floyd_warshall(graph, directed=False))


def ngrams(tokens: list[str], order: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[start : start + order]) for start in range(len(tokens) - order + 1)]


def sentence_bleu(hypothesis: list[str], reference: list[str]) -> float:
    order = min(4, len(hypothesis))
    if not order:
        return 0.0
    log_precisions = []
    for degree in range(1, order + 1):
        hypothesis_counts = Counter(ngrams(hypothesis, degree))
        reference_counts = Counter(ngrams(reference, degree))
        clipped = sum((hypothesis_counts & reference_counts).values())
        log_precisions.append(math.log((clipped + 1) / (sum(hypothesis_counts.values()) + 1)))
    length_penalty = min(0.0, 1.0 - len(reference) / len(hypothesis))
    return math.exp(length_penalty + sum(log_precisions) / order)


def lexical_scores(anchor: tuple[str, ...], branch: tuple[str, ...]) -> dict[str, float]:
    texts = anchor + branch
    step_tokens = [re.findall(r"[A-Za-z0-9_]+", text.lower()) for text in texts]
    distinct = []
    for degree in (1, 2):
        items = [item for tokens in step_tokens for item in ngrams(tokens, degree)]
        distinct.append(len(set(items)) / len(items) if items else 0.0)
    prototype = MATH_TOKEN_PATTERN.findall("\n".join(anchor).lower())
    alternative = MATH_TOKEN_PATTERN.findall("\n".join(branch).lower())
    bleu = 0.0
    if prototype and alternative:
        bleu = (sentence_bleu(prototype, alternative) + sentence_bleu(alternative, prototype)) / 2
    return {"Distinct1": distinct[0], "Distinct2": distinct[1], "InvSelfBLEU": 1 - bleu}


def score_traces(args, score_distances) -> pd.DataFrame:
    """Run the five nested interventions for each problem and replacement-order trial."""
    if args.trials < 1:
        raise ValueError("--trials must be positive.")
    pairs = load_pairs(args.input)
    encoder = SentenceEncoder(args)
    rows = []
    for trial in range(args.trials):
        print(f"Scoring trial {trial + 1}/{args.trials}", file=sys.stderr, flush=True)
        trial_seed = args.seed + 10007 * trial
        for index, pair in enumerate(pairs):
            order = list(range(len(pair.branch)))
            random.Random(trial_seed + 101 * index + 37).shuffle(order)
            raw = (f"Question: {pair.question}", f"Answer anchor for question: {pair.question}",
                   *pair.anchor, *pair.branch)
            for ratio in COLLAPSE_RATIOS:
                selected = min(len(order), math.floor(ratio * len(order) + 1e-12))
                effective = list(pair.branch)
                for step in order[:selected]:
                    effective[step] = pair.replacements[step]
                effective = tuple(effective)
                encoder.cache(raw + effective)
                distances = trajectory_distances(pair, effective, encoder.vectors)
                rows.append({
                    "trial": trial, "problem": pair.problem, "collapse_ratio": ratio,
                    "trial_seed": trial_seed, "realized_replacement_fraction": selected / len(order),
                    **score_distances(distances), **lexical_scores(pair.anchor, effective),
                })
    return pd.DataFrame(rows)
