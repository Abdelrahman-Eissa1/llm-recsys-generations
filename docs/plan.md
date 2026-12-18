# Study plan: "The newer, the better? Recommendation capabilities across LLM generations"

Dataset: Amazon Reviews, Electronics (laptops, tablets, phones, chargers, cables, cameras...).

## Hypotheses
- **H1 Accuracy.** Each newer generation ranks the held-out product higher than its predecessor in the same family (NDCG@10, paired Wilcoxon test, p < 0.05).
- **H2 Popularity bias.** Newer generations rely more on popular products (higher popularity percentile of the top 5) and therefore find niche products less often.
- **H3 Robustness.** Newer generations are less affected by candidate order and prompt wording, and give more consistent answers across repeated runs.

## Research questions
- **RQ1 Accuracy.** Do successive generations within a family rank the held-out product higher (HR@k, NDCG@k, MRR)?
- **RQ2 Popularity and niche taste.** Do newer generations lean more or less on popular items, and do they find the customer's next product when it is a niche (long-tail) product?
- **RQ3 Beyond accuracy.** How do novelty, category diversity, catalog coverage and overlap with other models change across generations?
- **RQ4 Robustness.** Are newer models less sensitive to candidate order (position bias), history length and prompt wording, and more consistent across repeated runs?
- **RQ5 Cost.** Are gains proportional to model size and latency?
- **RQ6 Attribution.** Which differences are about generation, and which are about family, size or prompting?

## Dataset
Amazon Reviews Electronics, 5-core (McAuley et al. 2015 / He & McAuley 2016 release): 192,370 users, 61,820 products with a title, 1,643,686 reviews (1999-2014). Amazon reviews are one of the two datasets of Hou et al. (2024), and the supervisor's description names them explicitly. A review is used as a proxy for a purchase. Tasks use 200 users (seed 42) out of the 7,869 with at least 21 reviews.

## Task (identical for every model)
- Each user's interactions are sorted by time. The last one is the held-out positive (leave-one-out).
- The prompt shows the previous H products (default H=10) as titles cut to 80 characters at a word boundary.
- The candidate set is the positive plus 19 products the user never reviewed, sampled uniformly with a fixed seed, in a fixed random order.
- The model returns its top-10 as candidate numbers. Unparseable or missing answers are filled at random, so a failure scores like a random ranker and is also reported as the "valid output %".
- Greedy decoding (temperature 0) unless an experiment says otherwise.

## Models
Two families, successive generations, open weights, same quantization (Q4_K_M), similar size class:

| Family | Pilot (CPU, run here) | Full study (GPU, recommended) |
|---|---|---|
| Qwen | Qwen2.5-3B (2024-09), Qwen3-4B-2507 (2025-08), Qwen3.5-4B (2026-03) | Qwen1.5-7B, Qwen2-7B, Qwen2.5-7B, Qwen3-8B, Qwen3.5-9B |
| Gemma | Gemma3-4B (2025-03), Gemma4-E4B (2026-04); Gemma3n-E4B (2025-06) dropped, empty output in llama.cpp | Gemma-7B, Gemma2-9B, Gemma3-12B, Gemma3n-E4B, Gemma4-E4B |
| Reference | Llama3.2-3B (2024-09) | optional: Llama-2-7B, Llama-3-8B, Llama-3.1-8B |

Baselines on the same tasks: Random, Popularity (most-reviewed first), ItemKNN (item-item cosine on training interactions).

## Experiments (each changes one factor relative to *main*)
| Name | Change | Pilot users | Full users |
|---|---|---|---|
| main | H=10, template "hou", random candidate order, T=0 | 60 | 200 |
| order_first / order_last | positive shown first / last | 20 each | 100 each |
| hist_5 / hist_20 | history length 5 / 20 | 20 each | 100 each |
| prompt_system / prompt_concise | two other wordings, same output instruction | 20 each | 100 each |
| repeat_t07 | temperature 0.7, 3 runs (5 in full) | 15 | 50 |

## Metrics
HR@1/5/10 (= Recall@k, one relevant item), NDCG@5/10, MRR; valid-output rate; popularity percentile of the top-5 within the candidate set and Spearman correlation between rank and popularity (popularity bias); Novelty@5 (self-information); ILD@5 (Jaccard distance of Amazon category labels); Coverage@5; HR@10 by positive-item popularity tercile (niche vs. mainstream); Jaccard@5 overlap between models; Jaccard between repeated runs (consistency); latency and output tokens (cost).

## Statistics
95% bootstrap confidence intervals over users; paired Wilcoxon signed-rank tests between consecutive generations of a family (same users). With 60 users only large effects are detectable, so the pilot is exploratory.
