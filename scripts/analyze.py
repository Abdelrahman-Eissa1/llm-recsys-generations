"""Compute all tables and figures from results/raw/*.jsonl.

  python scripts/analyze.py            -> results/tables/*.csv|.md, results/figures/*.png
"""
import json, sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recllm.data import load_processed, load_tasks
from recllm.baselines import run_baselines
from recllm.metrics import per_record, jaccard

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAM_COLOR = {"Qwen": "#257de0", "Gemma": "#f47230", "Llama": "#00b894", "baseline": "#8a8a8a"}
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
MAIN_H = 10  # history length of the main experiment
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def save(df, name, floatfmt=".3f"):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=floatfmt))


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="configs/models_pilot.yaml")
    args = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    mcfg = yaml.safe_load(open(ROOT / args.models))
    meta = {m["name"]: m for m in mcfg["models"]}
    ratings, items = load_processed(ROOT / "data/processed")
    tasks = load_tasks(ROOT / "data/processed/tasks.jsonl")
    pop = pd.read_csv(ROOT / "data/processed/item_popularity.csv", index_col=0)["n_ratings"]
    genres = {r.item: set(r.genres) for r in items.itertuples()}  # Amazon category labels (minus root)
    n_users = ratings.user.nunique()

    recs = []
    for p in sorted((ROOT / "results" / "raw").glob("*.jsonl")):
        recs += [json.loads(l) for l in open(p)]
    main_ids = {r["task_id"] for r in recs if r["exp"] == "main"}
    recs += run_baselines([t for t in tasks if t.task_id in main_ids], ratings, pop, H=MAIN_H, exp="main")
    df = pd.DataFrame(recs)
    M = pd.DataFrame([per_record(r, pop, genres, n_users) for r in recs])
    df = pd.concat([df.reset_index(drop=True), M], axis=1)
    df["family"] = df["model"].map(lambda m: meta.get(m, {}).get("family", "baseline"))
    df["generation"] = df["model"].map(lambda m: meta.get(m, {}).get("generation", 0))
    order = [m["name"] for m in sorted(mcfg["models"], key=lambda m: (m["family"], m["generation"]))
             if m["name"] in set(df.model)] + ["ItemKNN", "Popularity", "Random"]
    llms = [m for m in order if m in meta]
    df.to_pickle(ROOT / "results" / "all_records.pkl")

    # positive-item popularity bucket (niche vs mainstream), thresholds from the task set
    pos_pop = df.drop_duplicates("task_id").set_index("task_id")["positive"].map(lambda i: pop.get(i, 0))
    q = pos_pop.quantile([1 / 3, 2 / 3]).values
    df["pos_bucket"] = df["task_id"].map(lambda t: "tail" if pos_pop[t] <= q[0] else ("mid" if pos_pop[t] <= q[1] else "head"))

    main = df[df.exp == "main"]
    # ---------- T1 main accuracy + beyond accuracy ----------
    rows = []
    for m in order:
        d = main[main.model == m]
        if d.empty:
            continue
        top5 = d["ranking"].map(lambda r: r[:5])
        cov = len(set().union(*map(set, top5))) / len(set().union(*map(set, d["shown"])))
        lo, hi = boot_ci(d["ndcg@10"])
        rows.append({"model": m, "family": d.family.iloc[0], "n": len(d),
                     "HR@1": d["hit@1"].mean(), "HR@5": d["hit@5"].mean(), "HR@10": d["hit@10"].mean(),
                     "NDCG@5": d["ndcg@5"].mean(), "NDCG@10": d["ndcg@10"].mean(), "NDCG@10 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                     "MRR": d["mrr"].mean(), "valid output %": 100 * d["valid"].mean(),
                     "PopPct@5": d["pop_top@5"].mean(), "PopCorr": d["pop_corr"].mean(),
                     "Novelty@5": d["novelty@5"].mean(), "ILD@5": d["ild@5"].mean(), "Coverage@5": cov,
                     "latency s": d["latency_s"].mean(), "out tokens": d["completion_tokens"].mean(),
                     "params B": meta.get(m, {}).get("params_b"), "release": meta.get(m, {}).get("release")})
    t1 = pd.DataFrame(rows)
    save(t1, "T1_main")

    # ---------- T2 generation-to-generation paired tests (NDCG@10, HR@10, PopPct@5) ----------
    rows = []
    for fam in ["Qwen", "Gemma"]:
        ms = [m for m in llms if meta[m]["family"] == fam]
        for a, b in zip(ms, ms[1:]):
            da = main[main.model == a].set_index("task_id"); db = main[main.model == b].set_index("task_id")
            common = da.index.intersection(db.index)
            for met in ["ndcg@10", "hit@10", "pop_top@5", "novelty@5", "ild@5"]:
                x, y = da.loc[common, met], db.loc[common, met]
                diff = (y - x)
                p = wilcoxon(x, y, zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
                rows.append({"family": fam, "from": a, "to": b, "metric": met, "n": len(common),
                             "old": x.mean(), "new": y.mean(), "delta": diff.mean(), "wilcoxon p": p})
    save(pd.DataFrame(rows), "T2_generation_deltas")

    # ---------- T3 niche vs mainstream positives ----------
    t3 = main.groupby(["model", "pos_bucket"])["hit@10"].mean().unstack().reindex(order).dropna(how="all")
    t3 = t3[["head", "mid", "tail"]].reset_index()
    save(t3, "T3_hr10_by_positive_popularity")

    # ---------- T4 overlap between models (Jaccard@5 of top-5, main) ----------
    piv = main.set_index(["task_id", "model"])["ranking"]
    J = pd.DataFrame(index=llms, columns=llms, dtype=float)
    for a in llms:
        for b in llms:
            common = [t for t in main.task_id.unique() if (t, a) in piv.index and (t, b) in piv.index]
            J.loc[a, b] = np.mean([jaccard(piv[(t, a)][:5], piv[(t, b)][:5]) for t in common]) if common else np.nan
    J.round(3).reset_index().rename(columns={"index": "model"}).pipe(save, "T4_overlap_jaccard5")

    # ---------- T5 position bias / candidate order ----------
    rows = []
    for m in llms:
        d = df[df.model == m]
        ids20 = d[d.exp == "order_first"].task_id.unique()
        r = {"model": m}
        for e, lab in [("order_first", "pos first"), ("main", "random pos"), ("order_last", "pos last")]:
            x = d[(d.exp == e) & d.task_id.isin(ids20)]
            r[f"HR@10 {lab}"] = x["hit@10"].mean() if len(x) else np.nan
        mm = d[d.exp == "main"]
        r["top-1 is shown #1 (%)"] = 100 * np.mean([rk[0] == sh[0] for rk, sh in zip(mm.ranking, mm.shown)]) if len(mm) else np.nan
        # "list copying": top-5 (of the parsed answer) in strictly increasing presentation order (random: 1/120 = 0.8%)
        r["top-5 in shown order (%)"] = 100 * np.mean([all(x < y for x, y in zip(ix, ix[1:])) for ix in
            ([sh.index(i) for i in rk[:min(5, max(int(n), 2))]] for rk, sh, n in zip(mm.ranking, mm.shown, mm.n_parsed))]) if len(mm) else np.nan
        r["mean shown-pos of top-5 (1-20)"] = np.mean([np.mean([sh.index(i) + 1 for i in rk[:5]]) for rk, sh in zip(mm.ranking, mm.shown)]) if len(mm) else np.nan
        rows.append(r)
    save(pd.DataFrame(rows), "T5_position_bias")

    # ---------- T6 history length & prompt wording (same 20 users) ----------
    rows = []
    for m in llms:
        d = df[df.model == m]
        ids20 = d[d.exp == "hist_5"].task_id.unique()
        r = {"model": m}
        for e, lab in [("hist_5", "H=5"), ("main", "H=10"), ("hist_20", "H=20"),
                       ("prompt_system", "prompt: system"), ("prompt_concise", "prompt: concise")]:
            x = d[(d.exp == e) & d.task_id.isin(ids20)]
            r[f"NDCG@10 {lab}"] = x["ndcg@10"].mean() if len(x) else np.nan
        # stability to wording: Jaccard@5 between hou and the other two templates
        base = d[d.exp == "main"].set_index("task_id")["ranking"]
        for e in ["prompt_system", "prompt_concise"]:
            alt = d[d.exp == e].set_index("task_id")["ranking"]
            com = base.index.intersection(alt.index)
            r[f"Jacc@5 hou vs {e.split('_')[1]}"] = np.mean([jaccard(base[t][:5], alt[t][:5]) for t in com]) if len(com) else np.nan
        rows.append(r)
    save(pd.DataFrame(rows), "T6_history_and_prompt")

    # ---------- T7 consistency across repeated runs (T=0.7) ----------
    rows = []
    for m in llms:
        d = df[(df.model == m) & (df.exp == "repeat_t07")]
        if d.empty:
            continue
        js, ts, hr_sd = [], [], []
        for t, g in d.groupby("task_id"):
            rs = list(g.sort_values("run").ranking)
            for a, b in combinations(rs, 2):
                js.append(jaccard(a[:5], b[:5]))
                ts.append(jaccard(a[:10], b[:10]))
            hr_sd.append(g["hit@10"].std(ddof=0))
        greedy = df[(df.model == m) & (df.exp == "main") & df.task_id.isin(d.task_id)]
        rows.append({"model": m, "users": d.task_id.nunique(), "runs": d.run.nunique(),
                     "Jaccard@5 between runs": np.mean(js), "Jaccard@10 between runs": np.mean(ts),
                     "HR@10 (T=0.7 mean)": d["hit@10"].mean(), "HR@10 (T=0 same users)": greedy["hit@10"].mean(),
                     "users whose hit flips (%)": 100 * np.mean(np.array(hr_sd) > 0)})
    save(pd.DataFrame(rows), "T7_consistency")

    figures(t1, main, llms, meta, df, order)
    robustness_figure(llms, meta)
    print((TAB / "T1_main.md").read_text())


def figures(t1, main, llms, meta, df, order):
    # F1: NDCG@10 per model with 95% CI, grouped by family, baselines as reference lines
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    xs, labels = [], []
    llm_rows = t1[t1.model.isin(llms)].reset_index(drop=True)
    for i, r in llm_rows.iterrows():
        d = main[main.model == r.model]["ndcg@10"]
        lo, hi = boot_ci(d)
        ax.bar(i, r["NDCG@10"], width=0.6, color=FAM_COLOR[r.family], alpha=0.35 + 0.2 * meta[r.model]["generation"])
        ax.errorbar(i, r["NDCG@10"], yerr=[[r["NDCG@10"] - lo], [hi - r["NDCG@10"]]], color=TXT2, lw=1, capsize=3)
        labels.append(f"{r.model}\n({meta[r.model]['release']})")
    for name, ls in [("ItemKNN", "-"), ("Popularity", "--"), ("Random", ":")]:
        v = t1.loc[t1.model == name, "NDCG@10"]
        if len(v):
            ax.axhline(v.iloc[0], color=TXT2, ls=ls, lw=1)
            ax.text(len(llm_rows) - 0.45, v.iloc[0] + 0.004, name, va="bottom", ha="left", color=TXT2, fontsize=7.5)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("NDCG@10 (main, pilot)"); ax.set_xlim(-0.6, len(labels) + 0.6)
    ax.set_title("Ranking quality per model (bars: mean, whiskers: 95% bootstrap CI)", fontsize=9, color=TXT, loc="left")
    fig.savefig(FIG / "F1_ndcg_by_model.png"); plt.close(fig)

    # F2: small multiples, metric vs generation, one line per family
    mets = [("ndcg@10", "NDCG@10"), ("hit@1", "HR@1"), ("pop_top@5", "Popularity pct. of top-5"),
            ("novelty@5", "Novelty@5 (bits)"), ("ild@5", "Category diversity ILD@5"), ("latency_s", "Latency (s/query)")]
    fig, axs = plt.subplots(2, 3, figsize=(8.5, 4.6))
    for ax, (met, lab) in zip(axs.ravel(), mets):
        for fam in ["Qwen", "Gemma", "Llama"]:
            ms = [m for m in llms if meta[m]["family"] == fam]
            if not ms:
                continue
            ys = [main[main.model == m][met].mean() for m in ms]
            gx = [meta[m]["generation"] for m in ms]
            ax.plot(gx, ys, marker="o", ms=5, lw=2, color=FAM_COLOR[fam], label=fam)
        for name, ls in [("Popularity", "--"), ("Random", ":")]:
            v = main[main.model == name][met]
            if met != "latency_s" and len(v):
                ax.axhline(v.mean(), color=TXT2, ls=ls, lw=1)
        ax.set_title(lab, fontsize=8, color=TXT, loc="left"); ax.set_xticks([1, 2, 3])
        ax.set_xlabel("generation within family", fontsize=7)
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Metrics across generations (dashed: Popularity, dotted: Random)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "F2_metrics_vs_generation.png"); plt.close(fig)

    # F3: position bias - share of top-5 picks coming from each quarter of the candidate list
    fig, ax = plt.subplots(figsize=(7.2, 3))
    bins = ["1-5", "6-10", "11-15", "16-20"]
    w = 0.8 / len(llms)
    for j, m in enumerate(llms):
        mm = main[main.model == m]
        cnt = np.zeros(4)
        for rk, sh in zip(mm.ranking, mm.shown):
            for i in rk[:5]:
                cnt[sh.index(i) // 5] += 1
        ax.bar(np.arange(4) - 0.4 + w * (j + 0.5), cnt / cnt.sum() * 100, width=w * 0.9,
               color=FAM_COLOR[meta[m]["family"]], alpha=0.35 + 0.2 * meta[m]["generation"], label=m)
    ax.axhline(25, color=TXT2, ls=":", lw=1); ax.text(3.45, 25.5, "no bias", fontsize=7, color=TXT2)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"positions {b}" for b in bins])
    ax.set_ylabel("% of top-5 picks"); ax.legend(fontsize=6.5, frameon=False, ncol=3)
    ax.set_title("Position bias: where in the candidate list the top-5 picks come from", fontsize=9, color=TXT, loc="left")
    fig.savefig(FIG / "F3_position_bias.png"); plt.close(fig)

    # F4: overlap heatmap
    J = pd.read_csv(TAB / "T4_overlap_jaccard5.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(J.values.astype(float), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(J))); ax.set_xticklabels(J.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(J))); ax.set_yticklabels(J.index, fontsize=7); ax.grid(False)
    for i in range(len(J)):
        for j in range(len(J)):
            v = J.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else TXT)
    fig.colorbar(im, ax=ax, shrink=0.8, label="mean Jaccard of top-5")
    ax.set_title("Recommendation overlap between models", fontsize=9, color=TXT, loc="left")
    fig.savefig(FIG / "F4_overlap.png"); plt.close(fig)

    # F5: accuracy vs cost
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for m in llms:
        r = t1[t1.model == m].iloc[0]
        ax.scatter(r["latency s"], r["NDCG@10"], s=40, color=FAM_COLOR[meta[m]["family"]], zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(m, (r["latency s"], r["NDCG@10"]), fontsize=6.5, xytext=(4, 3), textcoords="offset points", color=TXT)
    ax.set_xlabel("mean latency per query on 4 CPU threads (s)"); ax.set_ylabel("NDCG@10")
    ax.set_title("Quality vs inference cost", fontsize=9, color=TXT, loc="left")
    fig.savefig(FIG / "F5_quality_vs_latency.png"); plt.close(fig)


def robustness_figure(llms, meta):
    t5 = pd.read_csv(TAB / "T5_position_bias.csv").set_index("model")
    t6 = pd.read_csv(TAB / "T6_history_and_prompt.csv").set_index("model")
    fam_models = [m for m in llms if meta[m]["family"] in ("Qwen", "Gemma") and not np.isnan(t6.loc[m, "NDCG@10 H=5"])]
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))
    panels = [("Candidate order (HR@10)", t5, ["HR@10 pos first", "HR@10 random pos", "HR@10 pos last"], ["first", "random", "last"]),
              ("History length (NDCG@10)", t6, ["NDCG@10 H=5", "NDCG@10 H=10", "NDCG@10 H=20"], ["H=5", "H=10", "H=20"]),
              ("Prompt wording (NDCG@10)", t6, ["NDCG@10 H=10", "NDCG@10 prompt: system", "NDCG@10 prompt: concise"], ["hou", "system", "concise"])]
    for ax, (title, t, cols, labs) in zip(axs, panels):
        for m in fam_models:
            ax.plot(range(3), t.loc[m, cols].values.astype(float), marker="o", ms=4, lw=1.8,
                    color=FAM_COLOR[meta[m]["family"]], alpha=0.35 + 0.2 * meta[m]["generation"], label=m)
        ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_title(title, fontsize=8.5, color=TXT, loc="left")
        ax.set_ylim(0, 1.05)
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.suptitle("Sensitivity to candidate order, history length and prompt wording (same 20 users per panel)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "F6_robustness.png"); plt.close(fig)


if __name__ == "__main__":
    main()
