"""Amazon Electronics loading and construction of the standardized ranking tasks.

Protocol (follows Hou et al., ECIR 2024, "LLMs are zero-shot rankers"):
  * interactions sorted by timestamp per user;
  * leave-one-out: the user's LAST interaction is the held-out positive (ground truth);
  * the H interactions before it form the user history shown to the LLM;
  * the candidate set = the positive + (C-1) negatives sampled uniformly from items the
    user never interacted with (fixed seed -> identical tasks for every model);
  * ties in timestamp (day resolution on Amazon) are broken by item id;
  * item popularity = number of reviews in the training part (all but each user's last item).
"""
from __future__ import annotations

import ast
import gzip
import html
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd


def clean_title(t: str, max_chars: int = 80) -> str:
    """Amazon titles are long and noisy (model numbers, compatibility lists, pack sizes).
    Keep the informative head: unescape HTML, collapse whitespace, then cut at a word boundary
    at <= max_chars and drop a dangling bracket/punctuation. Brand + product type + key spec
    are almost always in the first ~10 words."""
    t = html.unescape(t or "").replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        t = t[:max_chars].rsplit(" ", 1)[0]
        if t.count("(") > t.count(")"):
            t = t[: t.rfind("(")]
        t = t.rstrip(" ,;:-/+&(") + " ..."
    return t


def load_amazon_raw(raw_dir: str | Path, max_chars: int = 80):
    """Amazon Reviews (McAuley et al. 2015 release, 2014 crawl), Electronics 5-core.
    reviews_Electronics_5.json.gz: one JSON review per line (every user and item has >= 5 reviews).
    meta_Electronics.json.gz: one Python-literal dict per line (title, categories, ...)."""
    raw_dir = Path(raw_dir)
    rows = []
    with gzip.open(raw_dir / "reviews_Electronics_5.json.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            rows.append((r["reviewerID"], r["asin"], float(r["overall"]), int(r["unixReviewTime"])))
    rv = pd.DataFrame(rows, columns=["user_id", "asin", "rating", "ts"])
    asins = set(rv["asin"])
    meta = []
    with gzip.open(raw_dir / "meta_Electronics.json.gz", "rt") as f:
        for line in f:
            m = ast.literal_eval(line)
            if m["asin"] in asins:
                cats = sorted({c for path in m.get("categories", []) for c in path[1:]})  # drop root "Electronics"
                meta.append((m["asin"], m.get("title") or "", "|".join(cats)))
    meta = pd.DataFrame(meta, columns=["asin", "title_full", "genres"])
    # items without a title cannot be shown to an LLM -> drop them (and their reviews)
    meta = meta[meta["title_full"].str.strip() != ""]
    rv = rv[rv["asin"].isin(set(meta["asin"]))]
    item_ids = {a: i for i, a in enumerate(sorted(meta["asin"]))}
    user_ids = {u: i for i, u in enumerate(sorted(rv["user_id"].unique()))}
    ratings = pd.DataFrame({"user": rv["user_id"].map(user_ids), "item": rv["asin"].map(item_ids),
                            "rating": rv["rating"], "ts": rv["ts"]})
    items = meta.assign(item=meta["asin"].map(item_ids)).sort_values("item")
    items["title"] = items["title_full"].map(lambda t: clean_title(t, max_chars))
    return ratings.reset_index(drop=True), items[["item", "asin", "title", "title_full", "genres"]].reset_index(drop=True)


def load_processed(proc_dir: str | Path = "data/processed"):
    """Cached output of scripts/prepare_data.py: (ratings, items with genres as sets)."""
    proc_dir = Path(proc_dir)
    ratings = pd.read_csv(proc_dir / "ratings.csv.gz")
    items = pd.read_csv(proc_dir / "items.csv", keep_default_na=False)
    items["genres"] = items["genres"].map(lambda g: g.split("|") if g else [])
    return ratings, items


@dataclass
class Task:
    task_id: str
    user: int
    history: list[int]        # item ids, oldest -> newest
    history_ratings: list[float]
    candidates: list[int]     # item ids in the order shown to the model
    positive: int             # held-out item id


def build_tasks(ratings: pd.DataFrame, n_users: int, history_len: int, n_candidates: int,
                seed: int = 42, min_interactions: int | None = None) -> tuple[list[Task], pd.Series]:
    """Returns (tasks, item_popularity). Users are sampled uniformly among eligible users."""
    rng = np.random.default_rng(seed)
    min_interactions = min_interactions or history_len + 1
    r = ratings.sort_values(["user", "ts", "item"], kind="mergesort")
    last = r.groupby("user").tail(1)
    train = r.drop(last.index)
    popularity = train.groupby("item").size()
    all_items = np.array(sorted(r["item"].unique()))
    counts = r.groupby("user").size()
    eligible = np.array(sorted(counts[counts >= min_interactions].index))
    users = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    by_user = {u: g for u, g in r[r["user"].isin(users)].groupby("user")}
    tasks = []
    for u in sorted(users):
        g = by_user[u]
        pos = int(g["item"].iloc[-1])
        hist = g.iloc[:-1].tail(history_len)
        seen = set(g["item"].tolist())
        pool = np.setdiff1d(all_items, np.fromiter(seen, int))
        negs = rng.choice(pool, size=n_candidates - 1, replace=False).tolist()
        cands = negs + [pos]
        rng.shuffle(cands)
        tasks.append(Task(task_id=f"u{u}", user=int(u), history=[int(x) for x in hist["item"]],
                          history_ratings=[float(x) for x in hist["rating"]],
                          candidates=[int(x) for x in cands], positive=pos))
    return tasks, popularity


def save_tasks(tasks: list[Task], path: str | Path):
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(asdict(t)) + "\n")


def load_tasks(path: str | Path) -> list[Task]:
    with open(path) as f:
        return [Task(**json.loads(line)) for line in f]
