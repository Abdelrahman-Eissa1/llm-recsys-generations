"""Runs experiment conditions for one model and appends one JSON line per LLM call.

Resumable: records already present in the output file (same exp/model/task/run) are skipped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .data import Task
from .llm import invoke, make_chat_model
from .parse import parse_ranking
from .prompts import build_messages


def order_candidates(task: Task, order: str, rng: np.random.Generator) -> list[int]:
    c = list(task.candidates)
    if order == "as_built":          # random order fixed when tasks were built (same for all models)
        return c
    others = [x for x in c if x != task.positive]
    if order == "pos_first":
        return [task.positive] + others
    if order == "pos_last":
        return others + [task.positive]
    if order == "pos_middle":
        k = len(c) // 2
        return others[:k] + [task.positive] + others[k:]
    if order == "shuffle":           # a fresh seeded shuffle (used for repeated-order runs)
        rng.shuffle(c)
        return c
    raise ValueError(order)


def done_keys(path: Path) -> set:
    keys = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                keys.add((r["exp"], r["model"], r["task_id"], r["run"]))
    return keys


def run_condition(model_cfg: dict, exp: dict, tasks: list[Task], titles: dict[int, str], out_path: Path,
                  max_tokens: int = 256):
    keys = done_keys(out_path)
    repeats = exp.get("repeats", 1)
    temperature = exp.get("temperature", 0.0)
    H = exp["history_len"]
    todo = [(t, r) for r in range(repeats) for t in tasks[: exp.get("n_users", len(tasks))]
            if (exp["name"], model_cfg["name"], t.task_id, r) not in keys]
    if not todo:
        return
    with open(out_path, "a") as f:
        for task, run in tqdm(todo, desc=f"{model_cfg['name']} | {exp['name']}", leave=False):
            # one RNG per (task, run): identical candidate orders for every model
            rng = np.random.default_rng([task.user, run, 7])
            cands = order_candidates(task, exp.get("candidate_order", "as_built"), rng)
            hist = task.history[-H:]
            msgs = build_messages(exp.get("template", "hou"), [titles[i] for i in hist], [titles[i] for i in cands])
            # temperature 0 -> seed irrelevant; temperature>0 -> different seed per run
            llm = make_chat_model(model_cfg, temperature=temperature, seed=1000 + run, max_tokens=max_tokens)
            try:
                text, latency, ptok, ctok = invoke(llm, msgs)
                err = None
            except Exception as e:  # keep going, record the failure
                text, latency, ptok, ctok, err = "", None, None, None, repr(e)[:500]
            prng = np.random.default_rng([task.user, run, 11])
            ranking_pos, stats = parse_ranking(text, len(cands), prng)
            rec = {
                "exp": exp["name"], "model": model_cfg["name"], "family": model_cfg.get("family"),
                "task_id": task.task_id, "user": task.user, "run": run,
                "template": exp.get("template", "hou"), "history_len": H,
                "candidate_order": exp.get("candidate_order", "as_built"), "temperature": temperature,
                "shown": cands, "positive": task.positive,
                "ranking": [cands[i] for i in ranking_pos],
                "pos_shown_at": cands.index(task.positive),
                "raw": text, "error": err, "latency_s": latency,
                "prompt_tokens": ptok, "completion_tokens": ctok, **stats,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
