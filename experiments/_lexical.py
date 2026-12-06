"""Instruction lexical diversity baselines used in the paper."""

import math
import re
from collections import Counter
from typing import Sequence

import numpy as np

TOKEN_RE = re.compile(r"[A-Za-z0-9\x27]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    total = 0
    unique = set()
    for text in texts:
        toks = tokenize(text)
        grams = [tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))]
        total += len(grams)
        unique.update(grams)
    return float(len(unique) / total) if total else 0.0


def _modified_precision(candidate: list[str], references: list[list[str]], n: int) -> float:
    cand_counts = Counter(tuple(candidate[i : i + n]) for i in range(max(0, len(candidate) - n + 1)))
    if not cand_counts:
        return 0.0
    max_ref_counts: Counter = Counter()
    for ref in references:
        ref_counts = Counter(tuple(ref[i : i + n]) for i in range(max(0, len(ref) - n + 1)))
        for gram, count in ref_counts.items():
            max_ref_counts[gram] = max(max_ref_counts[gram], count)
    clipped = sum(min(count, max_ref_counts[gram]) for gram, count in cand_counts.items())
    return clipped / max(1, sum(cand_counts.values()))


def sentence_bleu(candidate: list[str], references: list[list[str]], max_n: int = 4) -> float:
    if not candidate or not references:
        return 0.0
    precisions = [max(_modified_precision(candidate, references, n), 1e-9) for n in range(1, max_n + 1)]
    cand_len = len(candidate)
    ref_lens = [len(r) for r in references]
    closest_ref_len = min(ref_lens, key=lambda rl: (abs(rl - cand_len), rl))
    bp = 1.0 if cand_len > closest_ref_len else math.exp(1.0 - closest_ref_len / max(1, cand_len))
    return float(bp * math.exp(sum(math.log(p) for p in precisions) / max_n))


def self_bleu(texts: Sequence[str], max_items: int = 200) -> float:
    if len(texts) <= 1:
        return 0.0
    if len(texts) > max_items:
        idx = np.linspace(0, len(texts) - 1, max_items).astype(int)
        texts = [texts[i] for i in idx]
    toks = [tokenize(t) for t in texts]
    return float(np.mean([sentence_bleu(cand, toks[:i] + toks[i + 1 :]) for i, cand in enumerate(toks)]))
