"""Accuracy and beyond-accuracy metrics for candidate rankings.

Per record (one ranking of one user's candidate set):
  rank            0-based position of the held-out positive in the model's ranking
  hit@k, ndcg@k   (single relevant item => Recall@k == HitRate@k); mrr
  pop_top@k       mean popularity *percentile within the candidate set* of the top-k items
                  (0.5 = no preference, 1.0 = always puts the most popular candidates first)
  pop_corr        Spearman correlation between ranking position (best=high) and item popularity
                  over all candidates (>0 = popularity bias)
  novelty@k       mean self-information -log2(pop/n_users) of top-k items
  ild@k           intra-list diversity: mean pairwise Jaccard distance of item categories (Amazon category labels) in top-k
Across records (computed in analysis.py): overlap between models, consistency across runs,
catalog coverage, and accuracy split by how niche the positive item is.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def per_record(rec: dict, popularity: pd.Series, genres: dict[int, set], n_users: int, ks=(1, 5, 10)) -> dict:
    ranking = rec["ranking"]
    rank = ranking.index(rec["positive"])
    out = {"rank": rank, "mrr": 1.0 / (rank + 1)}
    for k in ks:
        out[f"hit@{k}"] = float(rank < k)
        out[f"ndcg@{k}"] = 1.0 / np.log2(rank + 2) if rank < k else 0.0
    pops = np.array([popularity.get(i, 0) for i in ranking], dtype=float)
    pct = pd.Series(pops).rank(pct=True).to_numpy()  # percentile within candidate set
    score = -np.arange(len(ranking))  # higher = ranked better
    out["pop_corr"] = float(spearmanr(score, pops).statistic) if pops.std() > 0 else 0.0
    for k in (5, 10):
        top = ranking[:k]
        out[f"pop_top@{k}"] = float(pct[:k].mean())
        p = np.maximum(pops[:k], 1) / n_users
        out[f"novelty@{k}"] = float((-np.log2(p)).mean())
        out[f"ild@{k}"] = float(np.mean([1 - jaccard(genres[a], genres[b]) for a, b in combinations(top, 2)]))
    return out


def ranking_agreement(r1: list[int], r2: list[int], k: int = 5) -> dict:
    """Jaccard of top-k sets and Kendall tau of the full rankings (same candidate set)."""
    pos2 = {it: i for i, it in enumerate(r2)}
    tau = kendalltau(list(range(len(r1))), [pos2[i] for i in r1]).statistic
    return {f"jaccard@{k}": jaccard(r1[:k], r2[:k]), "kendall_tau": float(tau)}
