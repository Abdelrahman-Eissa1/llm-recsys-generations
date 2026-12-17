"""Run all experiments for all (or selected) models.

  python scripts/run_experiments.py --models configs/models_pilot.yaml --experiments configs/experiments_pilot.yaml
  python scripts/run_experiments.py ... --only Qwen2.5-3B --exp main

Models with a `gguf:` path are served automatically with llama-cpp-python's OpenAI-compatible
server (one model at a time). Models with `base_url:` are assumed to be already served
(Ollama, vLLM, a hosted API...). Results go to results/raw/<model>.jsonl and are resumable.
"""
import argparse, os, subprocess, sys, time, json, urllib.request
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recllm.data import load_tasks
from recllm.runner import run_condition
import pandas as pd


def wait_ready(url, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited")
        try:
            urllib.request.urlopen(url + "/models", timeout=5)
            return
        except Exception:
            time.sleep(2)
    raise TimeoutError(url)


def serve(cfg, port):
    log = open(ROOT / "results" / "logs" / f"server_{cfg['name']}.log", "w")
    cmd = [sys.executable, "-m", "llama_cpp.server", "--model", str(ROOT / cfg["gguf"]),
           "--n_ctx", str(cfg.get("n_ctx", 4096)), "--n_threads", str(cfg.get("n_threads", os.cpu_count())),
           "--port", str(port), "--model_alias", cfg["name"]]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}/v1"
    wait_ready(base, proc)
    return proc, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="configs/models_pilot.yaml")
    ap.add_argument("--experiments", default="configs/experiments_pilot.yaml")
    ap.add_argument("--tasks", default="data/processed/tasks.jsonl")
    ap.add_argument("--only", nargs="*", help="model names")
    ap.add_argument("--exp", nargs="*", help="experiment names")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--port", type=int, default=8077)
    a = ap.parse_args()
    os.chdir(ROOT)
    (ROOT / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
    mcfg = yaml.safe_load(open(a.models))
    exps = yaml.safe_load(open(a.experiments))["experiments"]
    if a.exp:
        exps = [e for e in exps if e["name"] in a.exp]
    tasks = load_tasks(a.tasks)
    items = pd.read_csv("data/processed/items.csv", keep_default_na=False)
    titles = dict(zip(items["item"], items["title"]))
    for m in mcfg["models"]:
        cfg = {**mcfg.get("defaults", {}), **m}
        if a.only and cfg["name"] not in a.only:
            continue
        proc = None
        try:
            if cfg.get("gguf"):
                proc, cfg["base_url"] = serve(cfg, a.port)
                cfg.setdefault("api_model", cfg["name"])
            out = ROOT / "results" / "raw" / f"{cfg['name']}.jsonl"
            for e in exps:
                t0 = time.time()
                run_condition(cfg, e, tasks, titles, out, max_tokens=a.max_tokens)
                print(f"[{time.strftime('%H:%M:%S')}] {cfg['name']} {e['name']} done in {time.time()-t0:.0f}s", flush=True)
        finally:
            if proc:
                proc.terminate(); proc.wait(30)


if __name__ == "__main__":
    main()
