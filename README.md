# The newer, the better? Recommendation capabilities across LLM generations

A controlled study of how **successive generations of open LLMs** (Qwen 2.5 → 3 → 3.5, Gemma 3 → 4, plus Llama 3.2 as a reference) behave as **zero-shot recommenders of electronics products** (laptops, tablets, phones, chargers, cables, cameras...) on the Amazon Reviews Electronics dataset. Every model gets identical purchase histories, candidate sets, candidate orders and prompts. Only the model changes.

The evaluation goes beyond accuracy. It also measures popularity bias, niche-item accuracy, novelty, diversity, agreement between models, sensitivity to candidate order, history length and prompt wording, consistency across repeated runs, and inference cost.

> Bachelor practical work. The numbers below come from a **CPU-only run** (60 users for the main experiment, 15–20 for the robustness experiments), so treat them as exploratory. The harness is set up for a larger GPU run (`configs/*_full.yaml`).

![NDCG@10 per model](results/figures/F1_ndcg_by_model.png)

## Hypotheses

Each hypothesis compares a model with its direct predecessor in the same family, on the same users:

- **H1 (accuracy).** Each newer generation ranks the held-out product higher than its predecessor (NDCG@10, paired Wilcoxon test). **Partly supported:** only Qwen2.5 → Qwen3 is a significant gain.
- **H2 (popularity bias).** Newer generations rely more on popular products and find niche products less often. **Rejected:** no model shows a meaningful popularity bias on products, in any generation.
- **H3 (robustness).** Newer generations are less affected by candidate order and prompt wording, and more consistent across runs. **Largely supported** for order and wording, not for consistency; Qwen3.5 partly regresses.

## Key findings

| Model (release) | NDCG@10 | HR@10 | HR@1 | HR@10 on niche products | Candidate #1 ranked first | Valid output |
|---|---|---|---|---|---|---|
| Qwen2.5-3B (2024-09) | 0.28 | 0.53 | 0.10 | 0.45 | 93% | 98% |
| Qwen3-4B-2507 (2025-08) | 0.49 | 0.78 | 0.25 | 0.75 | 3% | 100% |
| Qwen3.5-4B (2026-03) | 0.46 | 0.75 | 0.23 | 0.65 | 47% | 65% |
| Gemma3-4B (2025-03) | 0.39 | 0.73 | 0.15 | 0.75 | 53% | 87% |
| Gemma4-E4B (2026-04) | 0.45 | 0.72 | 0.27 | 0.70 | 12% | 90% |
| Llama3.2-3B (2024-09) | 0.31 | 0.60 | 0.10 | 0.55 | 93% | 88% |
| *ItemKNN baseline* | 0.50 | 0.78 | 0.28 | 0.50 | – | – |
| *Popularity baseline* | 0.47 | 0.77 | 0.27 | 0.30 | – | – |
| *Random baseline* | 0.21 | 0.43 | 0.03 | 0.40 | – | – |

*"Niche products": the third of held-out products with the fewest training reviews (20 users).*

- **"The newer, the better" holds only partly.** Qwen2.5 → Qwen3 is a large, significant gain (+0.21 NDCG@10, paired Wilcoxon p < 0.001). Gemma3 → Gemma4 is smaller and not significant on 60 users (+0.06), with the gain concentrated at the top of the list (HR@1 0.15 → 0.27). Qwen3 → Qwen3.5 brings no gain.
- **The newest Qwen regresses on several fronts.** Qwen3.5 often returns 5 items instead of the requested 10, falls back into position bias (first-listed candidate ranked first in 47% of answers, vs 3% for Qwen3), and is much less consistent across repeated runs.
- **Position bias is the clearest generation effect.** Older models largely copy the order of the candidate list; Qwen3 and Gemma4 mostly don't.
- **Almost no popularity bias on products, in any generation.** Unlike what Hou et al. report for movies and games, the LLMs do not prefer popular products (popularity percentile of the top-5 ≈ 0.55 for all models vs 0.90 for the Popularity baseline).
- **LLMs and collaborative baselines are complementary.** No LLM beats Popularity or ItemKNN overall, but recent LLMs find niche products far more often (≈0.70 vs 0.30–0.50 HR@10), while the baselines win on popular products.
- **Some things don't improve.** Longer histories (5 → 10 → 20 items) don't help any model, category diversity decreases slightly, and newer models are only more stable under prompt rewording, not more accurate with it.

More results: [`results/tables`](results/tables) (T1–T7) and [`results/figures`](results/figures) (F1–F6). Design rationale: [`docs/decisions.md`](docs/decisions.md). Study plan: [`docs/plan.md`](docs/plan.md).

| | |
|---|---|
| ![Metrics across generations](results/figures/F2_metrics_vs_generation.png) | ![Robustness](results/figures/F6_robustness.png) |

## Method in brief

- **Data.** Amazon Reviews 2014, Electronics 5-core: 192k users, 62k products with a title, 1.6M reviews. A review is treated as a purchase. 200 users with at least 21 reviews are sampled once (seed 42).
- **Task.** Leave-one-out by timestamp. The prompt shows the user's previous 10 products (titles cut to 80 characters at a word boundary) and 20 candidates (the held-out product plus 19 random products the user never reviewed, in a fixed shuffled order); the model returns its top 10. The prompt follows the Amazon template of Hou et al. (ECIR 2024): "I've purchased the following products in the past in order: ...".
- **Models.** Same quantization (GGUF Q4_K_M), same inference engine (llama.cpp via `llama-cpp-python`), greedy decoding, thinking modes off.
- **Metrics.** HR@k / Recall@k, NDCG@k, MRR, valid-output rate, popularity percentile and rank–popularity correlation, HR@10 by popularity of the target item, novelty, intra-list diversity of Amazon categories, Jaccard overlap between models and between runs, list-copying rate, latency. Bootstrap CIs and paired Wilcoxon tests.
- **Robustness experiments.** Each changes one factor: positive shown first or last, history length 5 or 20, two other prompt wordings, and three sampled runs at T=0.7.
- **Baselines.** Random, Popularity and ItemKNN on exactly the same tasks.

## Repository layout

```
src/recllm/        data.py (Amazon loading, title cleaning, task construction) · prompts.py
                   llm.py (LangChain backend factory) · parse.py (robust answer parsing)
                   runner.py (resumable runs) · baselines.py · metrics.py
scripts/           prepare_data.py · run_experiments.py · run_pilot_queue.sh · analyze.py
                   pull_docker_gguf.py · sync_results.sh
configs/           models_pilot.yaml (run here) · models_full.yaml (5 generations per family, Ollama)
                   experiments_pilot.yaml · experiments_full.yaml
results/           tables/ (T1–T7 as .md and .csv) · figures/ (F1–F6)
docs/              plan.md · decisions.md
```

The LLM backend is swappable: models are accessed only through LangChain chat models. A local llama.cpp server, Ollama, vLLM or any OpenAI-compatible API (Groq, OpenRouter, Together, ...) is a config change.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 1. get the Amazon Electronics files (see data/README.md), then build the fixed tasks
python scripts/prepare_data.py
# 2a. pilot: put the GGUF files in models/ (see configs/models_pilot.yaml), then
bash scripts/run_pilot_queue.sh          # ~5 h on 4 CPU cores, resumable
# 2b. or the full study with Ollama on a GPU
python scripts/run_experiments.py --models configs/models_full.yaml --experiments configs/experiments_full.yaml
# 3. tables and figures
python scripts/analyze.py                # add --models configs/models_full.yaml for the full run
```

## Limitations

- The samples are small (wide CIs); only the Qwen2.5 → Qwen3 step is statistically significant.
- Only three Qwen and two Gemma generations were run. Gemma-3n returned empty output in this inference stack and was excluded.
- Uniform random negatives favour popularity-based strategies; only heavy buyers (≥ 21 reviews) are covered; products are shown by title only.
- The Amazon data have been public since 2014 and may be part of the models' training data.

## References

- Hou et al. *Large Language Models are Zero-Shot Rankers for Recommender Systems.* ECIR 2024. [arXiv:2305.08845](https://arxiv.org/abs/2305.08845)
- Deldjoo et al. *A Review of Modern Recommender Systems Using Generative Models (Gen-RecSys).* KDD 2024. [arXiv:2404.00579](https://arxiv.org/abs/2404.00579)
- Vats, Jain, Raja & Chadha. *Exploring the Impact of Large Language Models on Recommender Systems: An Extensive Review.* 2024. [arXiv:2402.18590](https://arxiv.org/abs/2402.18590)
- Razavi et al. *Benchmarking Prompt Sensitivity in Large Language Models.* ECIR 2025. [arXiv:2502.06065](https://arxiv.org/abs/2502.06065)
- Chang et al. *A Survey on Evaluation of Large Language Models.* ACM TIST 15(3), 2024. [arXiv:2307.03109](https://arxiv.org/abs/2307.03109)
- McAuley, Targett, Shi & van den Hengel. *Image-Based Recommendations on Styles and Substitutes.* SIGIR 2015.
- He & McAuley. *Ups and Downs: Modeling the Visual Evolution of Fashion Trends with One-Class Collaborative Filtering.* WWW 2016.

## License

Code: MIT. The Amazon review data are not redistributed here; see the dataset page for its terms of use.
