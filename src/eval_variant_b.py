import argparse
import csv
import os

import torch
from PIL import Image

from diamond_env import (
    DEFAULT_OUTPUTS_DIR,
    FLUX_MODEL_ID,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_SEQ_LEN,
    NUM_NOISE_LEVELS,
    attach_diamond_src,
    resolve_diamond_dir,
)
from helpers.io import load_json, save_json
from helpers.metrics import (
    compute_clip_t,
    compute_detector_and_mae,
    compute_image_reward,
    load_detector,
    mean_std,
)
from helpers.trajectory import build_noise_levels, generate_along_route, validate_route

FALLBACK_ROUTE = [4, 3, 4, -3, 4, 4, -3, 2, 1, 4]
REWIND_SEED_OFFSET = 100
DEFAULT_SAMPLE_SEED = 4000


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None)
    parser.add_argument("--dataset", default="schnell/people_100")
    parser.add_argument("--baseline-steps", type=int, default=4)
    parser.add_argument("--num-levels", type=int, default=NUM_NOISE_LEVELS)
    parser.add_argument("--route", type=int, nargs="+", default=None)
    parser.add_argument("--out-dir", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step7_variant_b"))
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


def load_seed_sets(diamond_dir, dataset):
    dataset_dir = os.path.join(diamond_dir, "datasets", dataset)
    seed_sets = {}
    for name in sorted(os.listdir(dataset_dir)):
        csv_path = os.path.join(dataset_dir, name, "accepted_prompts.csv")
        if not os.path.isfile(csv_path):
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = [(row["prompt"], int(row["seed"])) for row in csv.DictReader(f)]
        seed_sets[name] = rows
    if not seed_sets:
        raise FileNotFoundError(f"no accepted_prompts.csv found under {dataset_dir}")
    return seed_sets


def default_route():
    for step_dir, fname in (("step6", "results_step6.json"), ("step5", "results_step5.json")):
        path = os.path.join(DEFAULT_OUTPUTS_DIR, step_dir, fname)
        if os.path.isfile(path):
            data = load_json(path, default={})
            if data.get("best_route"):
                return list(data["best_route"])
    return list(FALLBACK_ROUTE)


@torch.no_grad()
def generate_pair_images(
    pipe,
    items,
    route,
    levels_base,
    levels_route,
    baseline_steps,
    device,
    dtype,
    cache_dir,
):
    from utils.flux_helpers import decode_latents, encode_prompt, prepare_latents
    from utils.images import tensor_to_uint8
    from utils.seed import set_seed

    os.makedirs(cache_dir, exist_ok=True)
    base_imgs, route_imgs = [], []

    for idx, (prompt, seed) in enumerate(items):
        base_path = os.path.join(cache_dir, f"{idx:03d}_baseline.png")
        route_path = os.path.join(cache_dir, f"{idx:03d}_route.png")
        if os.path.isfile(base_path) and os.path.isfile(route_path):
            base_imgs.append(Image.open(base_path).convert("RGB"))
            route_imgs.append(Image.open(route_path).convert("RGB"))
            continue

        if idx % 25 == 0:
            print(f"  [{os.path.basename(cache_dir)}] generating {idx}/{len(items)}...")

        set_seed(seed)
        prompt_embeds, pooled_embeds, text_ids = encode_prompt(
            pipe, prompt, device, dtype, max_sequence_length=MAX_SEQ_LEN
        )
        latent_init, latent_ids = prepare_latents(pipe, seed, IMAGE_HEIGHT, IMAGE_WIDTH, device, dtype)

        latent_base = generate_along_route(
            pipe, prompt_embeds, pooled_embeds, text_ids,
            latent_init, latent_ids, levels=levels_base,
            route=[1] * baseline_steps, device=device, dtype=dtype,
            max_evals=baseline_steps,
        )
        latent_route = generate_along_route(
            pipe, prompt_embeds, pooled_embeds, text_ids,
            latent_init, latent_ids, levels=levels_route,
            route=route, device=device, dtype=dtype,
            rewind_seed=seed + REWIND_SEED_OFFSET,
        )

        base_pil = Image.fromarray(tensor_to_uint8(decode_latents(pipe, latent_base, IMAGE_HEIGHT, IMAGE_WIDTH)))
        route_pil = Image.fromarray(tensor_to_uint8(decode_latents(pipe, latent_route, IMAGE_HEIGHT, IMAGE_WIDTH)))
        base_pil.save(base_path)
        route_pil.save(route_path)
        base_imgs.append(base_pil)
        route_imgs.append(route_pil)

    return base_imgs, route_imgs


def evaluate_seed_set(pipe, detector, items, route, levels_base, levels_route, baseline_steps, device, dtype, cache_dir):
    base_imgs, route_imgs = generate_pair_images(
        pipe, items, route, levels_base, levels_route, baseline_steps, device, dtype, cache_dir
    )
    prompts = [p for p, _ in items]
    det = compute_detector_and_mae(detector, base_imgs, route_imgs, "cuda")
    return {
        "base": {
            "clip": compute_clip_t(base_imgs, prompts, "cuda"),
            "maf": det["base_maf"],
            "ir": compute_image_reward(base_imgs, prompts, "cuda"),
            "apr": det["base_apr"],
        },
        "route": {
            "clip": compute_clip_t(route_imgs, prompts, "cuda"),
            "maf": det["route_maf"],
            "ir": compute_image_reward(route_imgs, prompts, "cuda"),
            "apr": det["route_apr"],
            "mae": det["mae"],
            "mae_a": det["mae_a"],
            "mae_na": det["mae_na"],
        },
    }


def format_table(dataset, baseline_steps, route, base_metrics, route_metrics):
    return "\n".join([
        f"Dataset: {dataset} | Baseline steps: {baseline_steps} | Route: {route}",
        "Method        | CLIP-T         | MAF (%)        | ImageReward    | APR (%)       | MAE           | MAE(A)        | MAE(NA)",
        "-" * 125,
        f"Baseline      | {mean_std(base_metrics['clip']):<14} | {mean_std(base_metrics['maf']):<14} | {mean_std(base_metrics['ir']):<14} | {mean_std(base_metrics['apr']):<13} | -             | -             | -",
        f"MACRO-Routing | {mean_std(route_metrics['clip']):<14} | {mean_std(route_metrics['maf']):<14} | {mean_std(route_metrics['ir']):<14} | {mean_std(route_metrics['apr']):<13} | {mean_std(route_metrics['mae']):<13} | {mean_std(route_metrics['mae_a']):<13} | {mean_std(route_metrics['mae_na'])}",
    ])


def main():
    args = parse_args()
    diamond_dir = resolve_diamond_dir(args.diamond_dir)
    route = args.route if args.route is not None else default_route()
    validate_route(route, max_idx=args.num_levels)
    seed_sets = load_seed_sets(diamond_dir, args.dataset)

    if args.test_only:
        total = sum(len(v) for v in seed_sets.values())
        print(f"Test OK: {len(seed_sets)} seed sets ({total} items) for {args.dataset}, route={route}")
        return

    attach_diamond_src(diamond_dir)
    from diffusers import FluxPipeline
    from utils.flux_helpers import prepare_latents

    device, dtype = torch.device("cuda"), torch.bfloat16
    pipe = FluxPipeline.from_pretrained(FLUX_MODEL_ID, torch_dtype=dtype, local_files_only=True).to(device)
    pipe.enable_vae_tiling()

    sample_lat, _ = prepare_latents(pipe, DEFAULT_SAMPLE_SEED, IMAGE_HEIGHT, IMAGE_WIDTH, device, dtype)
    levels_base = build_noise_levels(pipe, sample_lat, num_levels=args.baseline_steps, device=device)
    levels_route = build_noise_levels(pipe, sample_lat, num_levels=args.num_levels, device=device)
    detector = load_detector("cuda", diamond_dir)

    os.makedirs(args.out_dir, exist_ok=True)
    partial_path = os.path.join(args.out_dir, "partial_results.json")
    partial = load_json(partial_path, default={})

    base_metrics = {"clip": [], "maf": [], "ir": [], "apr": []}
    route_metrics = {"clip": [], "maf": [], "ir": [], "apr": [], "mae": [], "mae_a": [], "mae_na": []}

    for set_idx, (seed_name, items) in enumerate(seed_sets.items(), start=1):
        if seed_name in partial:
            print(f"[{set_idx}/{len(seed_sets)}] Loaded cached metrics for {seed_name}")
            entry = partial[seed_name]
        else:
            print(f"[{set_idx}/{len(seed_sets)}] Running {seed_name} ({len(items)} items)...")
            cache_dir = os.path.join(args.out_dir, args.dataset.replace("/", "_"), seed_name)
            entry = evaluate_seed_set(
                pipe, detector, items, route, levels_base, levels_route, args.baseline_steps, device, dtype, cache_dir
            )
            partial[seed_name] = entry
            save_json(partial_path, partial)
            print(f"[{set_idx}/{len(seed_sets)}] {seed_name} done: MAF {entry['base']['maf']:.1f}% -> {entry['route']['maf']:.1f}%, APR {entry['base']['apr']:.3f}% -> {entry['route']['apr']:.3f}%")

        for k in base_metrics:
            base_metrics[k].append(entry["base"][k])
        for k in route_metrics:
            route_metrics[k].append(entry["route"][k])

    table = format_table(args.dataset, args.baseline_steps, route, base_metrics, route_metrics)
    out_path = os.path.join(args.out_dir, "metrics_variant_b.txt")
    print("\n" + table)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print("Saved Variant B results to:", out_path)


if __name__ == "__main__":
    main()
