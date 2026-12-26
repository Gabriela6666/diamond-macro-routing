import torch

from diamond_env import MAX_REWINDS, NUM_NOISE_LEVELS, STEP_BUDGET

FORWARD_MOVES = [1, 2, 3, 4]
REWIND_MOVES = [-1, -2, -3]
ALL_MOVES = FORWARD_MOVES + REWIND_MOVES

INIT_FWD_WEIGHT = 1.0
INIT_BWD_WEIGHT = 0.25
REJOIN_BUDGET = 2
MACRO_BETA = 1.8
MACRO_SMOOTHING = 0.05


def init_markov_table(
    max_idx=NUM_NOISE_LEVELS,
    budget=STEP_BUDGET,
    init_fwd=INIT_FWD_WEIGHT,
    init_bwd=INIT_BWD_WEIGHT,
):
    table = {}
    total = init_fwd * len(FORWARD_MOVES) + init_bwd * len(REWIND_MOVES)
    for idx in range(max_idx):
        for rem_budget in range(1, budget + 1):
            weights = {m: init_fwd / total for m in FORWARD_MOVES}
            weights.update({m: init_bwd / total for m in REWIND_MOVES})
            table[(idx, rem_budget)] = weights
    return table


def allowed_moves(
    idx,
    rem_budget,
    rewinds_used,
    prev_was_rewind,
    max_idx=NUM_NOISE_LEVELS,
    max_rewinds=MAX_REWINDS,
    rejoin_budget=REJOIN_BUDGET,
):
    max_fwd = max(FORWARD_MOVES)
    candidates = []

    for m in FORWARD_MOVES:
        next_idx = idx + m
        next_budget = rem_budget - 1
        if next_budget == 0:
            if next_idx == max_idx:
                candidates.append(m)
            continue
        if next_idx >= max_idx:
            continue
        if max_idx - next_idx > next_budget * max_fwd:
            continue
        # if no rewinds are left, we need enough distance to advance by at least +1 per step
        no_more_rewinds = (rewinds_used >= max_rewinds) or (next_budget <= rejoin_budget)
        if no_more_rewinds and (max_idx - next_idx < next_budget):
            continue
        candidates.append(m)

    can_rewind = (rem_budget > rejoin_budget) and (rewinds_used < max_rewinds) and (not prev_was_rewind)
    if can_rewind:
        for m in REWIND_MOVES:
            next_idx = idx + m
            if next_idx < 0:
                continue
            if max_idx - next_idx > rem_budget * max_fwd:
                continue
            no_more_after = (rewinds_used + 1 >= max_rewinds) or (rem_budget - 1 <= rejoin_budget)
            if no_more_after and (max_idx - next_idx < rem_budget):
                continue
            candidates.append(m)

    return candidates


def sample_route(
    table,
    rng,
    max_idx=NUM_NOISE_LEVELS,
    budget=STEP_BUDGET,
    max_rewinds=MAX_REWINDS,
    rejoin_budget=REJOIN_BUDGET,
):
    idx = 0
    rem_budget = budget
    rewinds_used = 0
    prev_was_rewind = False
    route = []
    trajectory = []

    while rem_budget > 0:
        moves = allowed_moves(
            idx,
            rem_budget,
            rewinds_used,
            prev_was_rewind,
            max_idx=max_idx,
            max_rewinds=max_rewinds,
            rejoin_budget=rejoin_budget,
        )
        state_weights = table[(idx, rem_budget)]
        weights = [state_weights[m] for m in moves]
        move = rng.choices(moves, weights=weights, k=1)[0]

        route.append(move)
        trajectory.append((idx, rem_budget, move))
        idx += move
        if move > 0:
            rem_budget -= 1
            prev_was_rewind = False
        else:
            rewinds_used += 1
            prev_was_rewind = True

    return route, trajectory


def update_markov_table(table, elite_items, beta=MACRO_BETA, smoothing=MACRO_SMOOTHING):
    if not elite_items:
        return

    # negate scores before softmax because lower artifact score is better
    scores = torch.tensor([item[0] for item in elite_items], dtype=torch.float64)
    weights = torch.softmax(-beta * scores, dim=0).tolist()

    # initialize counts with smoothed copy of previous probabilities
    counts = {}
    for state, row in table.items():
        counts[state] = {m: smoothing * p for m, p in row.items()}

    for w, (_, _, traj) in zip(weights, elite_items):
        for idx, rem_budget, move in traj:
            counts[(idx, rem_budget)][move] += w

    # normalize each row back to probabilities
    for state, row in counts.items():
        row_sum = sum(row.values())
        if row_sum > 0:
            table[state] = {m: val / row_sum for m, val in row.items()}


def save_convergence_plot(history, out_path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    rounds = [h["round"] for h in history]
    round_best = [h["round_best_score"] for h in history]
    best_so_far = [h["best_so_far_score"] for h in history]

    plt.figure(figsize=(8, 4.5))
    plt.plot(rounds, round_best, marker="o", label="Round best")
    plt.plot(rounds, best_so_far, marker="s", linestyle="--", label="Best so far")
    plt.xlabel("Round")
    plt.ylabel("Artifact pixels (%)")
    plt.title("Step 5: Markov Route Search Convergence")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
