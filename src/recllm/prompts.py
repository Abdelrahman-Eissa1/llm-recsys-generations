"""Prompt templates. Every model gets exactly the same text for a given (task, template).

All templates share the same output instruction so that differences come from wording only.
Template "hou" mirrors the sequential prompt of Hou et al. (ECIR 2024).
"""
from __future__ import annotations

# Asking for the top-10 (not a full permutation of 20) halves generation cost and, in our pilot
# tests, avoided the degenerate answer "1, 2, 3, ..., 20" that small models gave when asked to
# list every number (see docs/decisions.md). Metrics are computed @1/@5/@10.
# v2: the instruction no longer contains concrete example numbers: with "e.g. [12], [3], [17]"
# Llama3.2-3B copied 12, 3, 17 as its first picks for most users (example anchoring).
TOP_K = 10
OUTPUT_INSTRUCTION = (
    "Think about which candidates fit the needs and devices shown in the history, but output ONLY the "
    "bracketed numbers of the " + str(TOP_K) + " best candidates, best first, separated by commas, "
    "in the format [a], [b], [c], ... where a, b, c are candidate numbers. Write nothing else."
)

SYSTEM = "You are a product recommender system for an electronics store."

TEMPLATES = {
    # Hou et al. 2024 style, user voice (their Amazon prompt: "I've purchased the following products")
    "hou": (
        "I've purchased the following products in the past in order:\n{history}\n\n"
        "Now there are {n} candidate products that I can consider to purchase next:\n{candidates}\n\n"
        "Please rank these {n} products by measuring the possibilities that I would like to purchase "
        "next most, according to the given purchasing records.\n" + OUTPUT_INSTRUCTION
    ),
    # neutral, third-person system wording
    "system": (
        "A customer of an electronics store bought these products, from oldest to most recent:\n{history}\n\n"
        "Candidate products:\n{candidates}\n\n"
        "Rank the {n} candidates from the product the customer is most likely to buy next to the "
        "least likely.\n" + OUTPUT_INSTRUCTION
    ),
    # minimal wording
    "concise": (
        "Purchase history (old to new):\n{history}\n\nCandidates:\n{candidates}\n\n"
        "Rank the candidates for this customer.\n" + OUTPUT_INSTRUCTION
    ),
}


def fmt_history(titles: list[str]) -> str:
    return "\n".join(f"- {t}" for t in titles)  # bullets, so history is never confused with candidate numbers


def fmt_candidates(titles: list[str]) -> str:
    return "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(titles))


def build_messages(template: str, history_titles: list[str], candidate_titles: list[str]):
    n = len(candidate_titles)
    user = TEMPLATES[template].format(history=fmt_history(history_titles),
                                      candidates=fmt_candidates(candidate_titles), n=n)
    return [("system", SYSTEM), ("human", user)]
