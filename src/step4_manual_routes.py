import argparse
import os

from diamond_env import DEFAULT_CONFIGS_DIR, DEFAULT_OUTPUTS_DIR, NUM_NOISE_LEVELS, STEP_BUDGET
from helpers.io import load_json, save_json
from helpers.trajectory import validate_route
from step3_evaluator import RouteEvaluator


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None, help="Path to cloned DIAMOND repository")
    parser.add_argument("--routes-file", default=os.path.join(DEFAULT_CONFIGS_DIR, "custom_routes.json"))
    parser.add_argument("--out-dir", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step4"))
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


def format_table(baseline_score, results):
    lines = [
        f"{'Rank':<5} {'Name':<30} {'Score (%)':>10} {'vs Base':>10}  Route",
        "-" * 92,
        f"{'BASE':<5} {'baseline_8_uniform':<30} {baseline_score:>10.4f} {0.0:>+10.4f}  {[1] * STEP_BUDGET}",
        "-" * 92,
    ]
    for rank, item in enumerate(sorted(results, key=lambda r: r["score"]), start=1):
        delta = item["score"] - baseline_score
        lines.append(
            f"{rank:<5} {item['name']:<30} {item['score']:>10.4f} {delta:>+10.4f}  {item['route']}"
        )
    return "\n".join(lines)


def main():
    args = parse_args()
    routes = load_json(args.routes_file)
    if not routes:
        raise ValueError(f"no routes in {args.routes_file}")
    for route in routes.values():
        validate_route(route, max_idx=NUM_NOISE_LEVELS)

    if args.test_only:
        print(f"Test OK: validated {len(routes)} routes from {args.routes_file}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    evaluator = RouteEvaluator(diamond_dir=args.diamond_dir)
    baseline_score = evaluator.evaluate_route([1] * STEP_BUDGET, use_baseline_8_levels=True)

    results = []
    for name, route in routes.items():
        score = evaluator.evaluate_route(route)
        results.append({"name": name, "route": route, "score": score})

    table = format_table(baseline_score, results)
    print("\n" + table)

    with open(os.path.join(args.out_dir, "summary_step4.txt"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    save_json(
        os.path.join(args.out_dir, "results_step4.json"),
        {"baseline_8_uniform": baseline_score, "results": sorted(results, key=lambda r: r["score"])},
    )
    print("Saved Step 4 results to:", args.out_dir)


if __name__ == "__main__":
    main()
