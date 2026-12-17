"""Turn a free-text LLM answer into a full permutation of candidate positions."""
from __future__ import annotations

import re

import numpy as np

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_reasoning(text: str) -> str:
    text = THINK_RE.sub("", text or "")
    if "</think>" in text:  # unterminated opening tag elided by the template
        text = text.split("</think>")[-1]
    return text.strip()


def parse_ranking(text: str, n: int, rng: np.random.Generator, top_k: int = 10):
    """Returns (ranking as 0-based candidate positions, stats dict).

    The model is asked for its top-k. Numbers outside 1..n and duplicates are dropped; only the
    first top_k valid numbers are kept. All remaining candidates are appended in a random (seeded)
    order, so a model that answers nothing scores exactly like a random ranker.
    """
    body = strip_reasoning(text)
    # prefer bracketed numbers "[12]"; fall back to bare numbers if the model dropped the brackets
    nums = [int(x) for x in re.findall(r"\[(\d+)\]", body)] or [int(x) for x in re.findall(r"\b\d+\b", body)]
    seen, ranking, invalid, dup = set(), [], 0, 0
    for x in nums:
        if not 1 <= x <= n:
            invalid += 1
            continue
        if x - 1 in seen:
            dup += 1
            continue
        seen.add(x - 1)
        ranking.append(x - 1)
    ranking = ranking[:top_k]
    seen = set(ranking)
    missing = [i for i in range(n) if i not in seen]
    rng.shuffle(missing)
    stats = {"n_parsed": len(ranking), "n_invalid": invalid, "n_dup": dup,
             "n_missing_topk": max(0, top_k - len(ranking)),
             "valid": len(ranking) == top_k and invalid == 0 and dup == 0}
    return ranking + missing, stats
