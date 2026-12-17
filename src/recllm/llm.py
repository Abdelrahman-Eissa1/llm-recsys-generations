"""LangChain backend factory: the experiment code only ever sees a LangChain chat model.

Changing where a model runs (local llama.cpp server, Ollama, vLLM, a hosted API) is a config
change, not a code change. Supported `backend` values:
  openai_compat : any OpenAI-compatible endpoint (llama.cpp server, vLLM, LM Studio,
                  Ollama's /v1, Groq, OpenRouter, Together...). Needs base_url (+ api_key).
  ollama        : native Ollama (langchain-ollama).
"""
from __future__ import annotations

import os
import time


def make_chat_model(cfg: dict, temperature: float = 0.0, seed: int | None = 0, max_tokens: int = 256):
    backend = cfg["backend"]
    if backend == "openai_compat":
        from langchain_openai import ChatOpenAI
        extra = dict(cfg.get("extra_body") or {})
        return ChatOpenAI(
            model=cfg.get("api_model", cfg["name"]),
            base_url=cfg["base_url"],
            api_key=os.environ.get(cfg.get("api_key_env", ""), "not-needed"),
            temperature=temperature, max_tokens=max_tokens, seed=seed,
            timeout=cfg.get("timeout", 600), max_retries=2,
            extra_body=extra or None,
        )
    if backend == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=cfg["api_model"], temperature=temperature, seed=seed,
                          num_predict=max_tokens, base_url=cfg.get("base_url", "http://localhost:11434"),
                          reasoning=cfg.get("reasoning", False))
    raise ValueError(f"unknown backend {backend}")


def invoke(model, messages):
    """Calls the model; returns (text, latency_s, prompt_tokens, completion_tokens)."""
    t0 = time.perf_counter()
    msg = model.invoke(messages)
    dt = time.perf_counter() - t0
    usage = getattr(msg, "usage_metadata", None) or {}
    return msg.content, dt, usage.get("input_tokens"), usage.get("output_tokens")
