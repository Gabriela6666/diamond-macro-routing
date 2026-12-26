import argparse
import os
import random

from diamond_env import DEFAULT_OUTPUTS_DIR, NUM_NOISE_LEVELS, STEP_BUDGET
from helpers.io import save_json
from helpers.markov import (
    MACRO_BETA,
    MACRO_SMOOTHING,
    init_markov_table,
    sample_route,
    save_convergence_plot,
    update_markov_table,
)
from helpers.trajectory import validate_route
from step3_evaluator import RouteEvaluator

MAX_RESAMPLE_TRIES = 10


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None, help="Path to cloned DIAMOND repository")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--routes-per-round", type=int, default=32)
    parser.add_argument("--elite-k", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step5"))
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


def _top_seen_routes(seen_routes, limit=5):
    sorted_items = sorted(seen_routes.items(), key=lambda kv: kv[1])
    return [{"route": list(rt), "score": sc} for rt, sc in sorted_items[:limit]]


def save_step5_outputs(out_dir, baseline_score, summary):
    summary["baseline_8_uniform"] = baseline_score
    lines = [
        f"Baseline (8 uniform steps): {baseline_score:.4f}%",
        f"Best found route: {summary['best_route']} -> {summary['best_score']:.4f}%",
        "",
        "Top 5 routes:",
    ]
    for i, item in enumerate(summary["top_5_routes"], start=1):
        lines.append(f"  {i}. {item['score']:.4f}% | {item['route']}")

    summary_txt = "\n".join(lines)
    with open(os.path.join(out_dir, "summary_step5.txt"), "w", encoding="utf-8") as f:
        f.write(summary_txt + "\n")
    save_json(os.path.join(out_dir, "results_step5.json"), summary)
    save_convergence_plot(summary["history"], os.path.join(out_dir, "convergence_step5.png"))
    return summary_txt


def select_unique_elites(round_items, elite_k):
    round_items.sort(key=lambda x: x[0])
    elites = []
    seen_keys = set()
    for item in round_items:
        key = tuple(item[1])
        if key not in seen_keys:
            seen_keys.add(key)
            elites.append(item)
            if len(elites) == elite_k:
                break
    return elites


def run_search(
    eval_fn,
    validate_fn=None,
    rounds=15,
    routes_per_round=32,
    elite_k=6,
    lr=0.5,
    seed=42,
    on_round_end=None,
):
    rng = random.Random(seed)
    table = init_markov_table()
    seen_routes = {}
    history = []
    best_so_far_score = float("inf")
    best_so_far_route = None

    for r in range(1, rounds + 1):
        round_items = []
        round_seen = set()

        for _ in range(routes_per_round):
            route, traj = sample_route(table, rng)
            for _ in range(MAX_RESAMPLE_TRIES):
                key = tuple(route)
                if key not in seen_routes and key not in round_seen:
                    break
                route, traj = sample_route(table, rng)

            key = tuple(route)
            round_seen.add(key)

            if validate_fn is not None:
                validate_fn(route, max_idx=NUM_NOISE_LEVELS)
            score = eval_fn(route)
            seen_routes[key] = score
            round_items.append((score, route, traj))

        # keep unique routes in elites so one route cannot take multiple slots
        elites = select_unique_elites(round_items, elite_k)
        update_markov_table(table, elites, beta=MACRO_BETA, smoothing=MACRO_SMOOTHING)

        round_best_score, round_best_route, _ = elites[0]
        elite_mean = sum(x[0] for x in elites) / len(elites)
        if round_best_score < best_so_far_score:
            best_so_far_score = round_best_score
            best_so_far_route = list(round_best_route)

        history.append({
            "round": r,
            "round_best_score": round_best_score,
            "elite_mean_score": elite_mean,
            "best_so_far_score": best_so_far_score,
            "round_best_route": round_best_route,
        })
        print(
            f"[Round {r:02d}/{rounds:02d}] "
            f"round_best={round_best_score:.4f}% | "
            f"top{elite_k}_mean={elite_mean:.4f}% | "
            f"best_so_far={best_so_far_score:.4f}% | "
            f"route={round_best_route}"
        )
        if on_round_end is not None:
            on_round_end({
                "best_route": best_so_far_route,
                "best_score": best_so_far_score,
                "top_5_routes": _top_seen_routes(seen_routes),
                "history": list(history),
            })

    return {
        "best_route": best_so_far_route,
        "best_score": best_so_far_score,
        "top_5_routes": _top_seen_routes(seen_routes),
        "history": history,
    }


def run_mock_test(lr, seed):
    def mock_eval(route):
        num_rewinds = sum(1 for m in route if m < 0)
        return float(abs(num_rewinds - 2)) + 0.01 * sum(abs(m) for m in route)

    summary = run_search(
        eval_fn=mock_eval,
        rounds=3,
        routes_per_round=16,
        elite_k=4,
        lr=lr,
        seed=seed,
    )
    print("Test OK: mock route", summary["best_route"], "score", summary["best_score"])


def main():
    args = parse_args()
    if args.test_only:
        run_mock_test(args.lr, args.seed)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    evaluator = RouteEvaluator(diamond_dir=args.diamond_dir)
    baseline_score = evaluator.evaluate_route([1] * STEP_BUDGET, use_baseline_8_levels=True)

    summary = run_search(
        eval_fn=evaluator.evaluate_route,
        validate_fn=validate_route,
        rounds=args.rounds,
        routes_per_round=args.routes_per_round,
        elite_k=args.elite_k,
        lr=args.lr,
        seed=args.seed,
        on_round_end=lambda s: save_step5_outputs(args.out_dir, baseline_score, s),
    )
    summary_txt = save_step5_outputs(args.out_dir, baseline_score, summary)
    print("\n" + summary_txt)
    print("Saved Step 5 results to:", args.out_dir)


if __name__ == "__main__":
    main()
