"""Build the fixed ranking tasks once; every model is evaluated on exactly these files.

Dataset: Amazon Reviews, Electronics 5-core (McAuley et al. 2015 release). Users need >= 21
reviews so that every user has a 20-item history plus one held-out item; the prompts of the
main experiment use the last 10 history items, the history-length experiment uses 5 / 10 / 20.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recllm.data import load_amazon_raw, build_tasks, save_tasks

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw/amazon_electronics")
ap.add_argument("--out", default="data/processed")
ap.add_argument("--n-users", type=int, default=200)
ap.add_argument("--history-len", type=int, default=20, help="max history stored; prompts use the last H")
ap.add_argument("--n-candidates", type=int, default=20)
ap.add_argument("--title-chars", type=int, default=80)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

ratings, items = load_amazon_raw(a.raw, a.title_chars)
tasks, pop = build_tasks(ratings, a.n_users, a.history_len, a.n_candidates, seed=a.seed)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
save_tasks(tasks, out / "tasks.jsonl")
ratings.to_csv(out / "ratings.csv.gz", index=False)
pop.rename("n_ratings").to_csv(out / "item_popularity.csv")
items.to_csv(out / "items.csv", index=False)
counts = ratings.groupby("user").size()
meta = {"dataset": "Amazon Reviews 2014, Electronics 5-core", "n_users_total": int(ratings.user.nunique()),
        "n_items": int(ratings.item.nunique()), "n_ratings": len(ratings),
        "n_users_eligible": int((counts >= a.history_len + 1).sum()), "n_tasks": len(tasks),
        "title_chars_mean_full": round(float(items.title_full.str.len().mean()), 1),
        "title_chars_mean_shown": round(float(items.title.str.len().mean()), 1),
        "titles_truncated_share": round(float((items.title != items.title_full).mean()), 3), **vars(a)}
json.dump(meta, open(out / "meta.json", "w"), indent=2)
print(json.dumps(meta, indent=2))
