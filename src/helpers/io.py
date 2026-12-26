import json
import os

from diamond_env import DEFAULT_CONFIGS_DIR


def load_json(path, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_step1_prompts_and_seeds(prompts_path=None):
    target = prompts_path or os.path.join(DEFAULT_CONFIGS_DIR, "step1_prompts.json")
    data = load_json(target)
    prompts, seeds = data["prompts"], data["seeds"]
    if len(prompts) != len(seeds):
        raise ValueError("length mismatch between prompts and seeds")
    return [(f"{idx:02d}", p, s) for idx, (p, s) in enumerate(zip(prompts, seeds))]


def load_validation_prompts(path):
    data = load_json(path)
    return list(data.get("prompts_16", [])), list(data.get("prompts_100", []))


def load_top_routes(path):
    data = load_json(path)
    top_5 = [item["route"] for item in data.get("top_5_routes", [])]
    if not top_5 and data.get("best_route"):
        top_5 = [data["best_route"]]
    if not top_5:
        raise ValueError(f"no routes found in {path}")
    return top_5
