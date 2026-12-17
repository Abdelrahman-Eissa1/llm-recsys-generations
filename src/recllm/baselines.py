"""Non-LLM reference rankers on exactly the same tasks: Random, Popularity, ItemKNN.

They show what "good" and "trivial" look like on this candidate-ranking task, so LLM numbers
can be read in context (a model that only ranks by popularity should look like `Popularity`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .data import Task


def _record(name, exp, task, H, ranking):
    return {"exp": exp, "model": name, "family": "baseline", "task_id": task.task_id, "user": task.user,
            "run": 0, "template": None, "history_len": H, "candidate_order": "as_built", "temperature": 0.0,
            "shown": task.candidates, "positive": task.positive, "ranking": ranking,
            "pos_shown_at": task.candidates.index(task.positive), "raw": "", "error": None,
            "latency_s": 0.0, "prompt_tokens": None, "completion_tokens": None,
            "n_parsed": 10, "n_invalid": 0, "n_dup": 0, "n_missing_topk": 0, "valid": True}


def run_baselines(tasks: list[Task], ratings: pd.DataFrame, popularity: pd.Series, H: int, exp="main", seed=0):
    rng = np.random.default_rng(seed)
    # training interactions = everything except each user's last item (no leakage of the positive)
    r = ratings.sort_values(["user", "ts", "item"], kind="mergesort")
    train = r.drop(r.groupby("user").tail(1).index)
    uids = {u: i for i, u in enumerate(train["user"].unique())}
    iids = {it: i for i, it in enumerate(sorted(ratings["item"].unique()))}
    X = sparse.csr_matrix((np.ones(len(train)), (train["user"].map(uids), train["item"].map(iids))),
                          shape=(len(uids), len(iids)))
    Xc = X.tocsc()
    norms = np.sqrt(np.asarray(Xc.multiply(Xc).sum(0))).ravel() + 1e-9
    out = []
    for t in tasks:
        cands = t.candidates
        out.append(_record("Random", exp, t, H, list(rng.permutation(cands))))
        pop = [popularity.get(c, 0) for c in cands]
        out.append(_record("Popularity", exp, t, H, [c for _, c in sorted(zip(pop, cands), key=lambda z: -z[0])]))
        hist = [iids[i] for i in t.history[-H:]]
        cidx = [iids[c] for c in cands]
        sim = (Xc[:, cidx].T @ Xc[:, hist]).toarray() / np.outer(norms[cidx], norms[hist])
        score = sim.sum(1)
        out.append(_record("ItemKNN", exp, t, H, [cands[i] for i in np.argsort(-score, kind="stable")]))
    return out
