import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image

from diamond_env import (
    ARTIFACT_THRESHOLD,
    DEFAULT_CONFIGS_DIR,
    DEFAULT_OUTPUTS_DIR,
    FLUX_MODEL_ID,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_SEQ_LEN,
    NUM_NOISE_LEVELS,
    STEP_BUDGET,
    attach_diamond_src,
    build_detector,
)
from helpers.io import load_json, load_top_routes, load_validation_prompts, save_json
from helpers.trajectory import build_noise_levels, generate_along_route, validate_route

VAL_SEED_OFFSET = 1000
REWIND_SEED_OFFSET = 100


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None, help="Path to cloned DIAMOND repository")
    parser.add_argument("--prompts-file", default=os.path.join(DEFAULT_CONFIGS_DIR, "validation_prompts.json"))
    parser.add_argument("--step5-results", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step5", "results_step5.json"))
    parser.add_argument("--out-dir", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step6"))
    parser.add_argument("--base-seed", type=int, default=7000)
    parser.add_argument("--max-pairs", type=int, default=100)
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def precompute_embeddings(pipe, prompts, device, dtype):
    from utils.flux_helpers import encode_prompt

    return [encode_prompt(pipe, p, device, dtype, max_sequence_length=MAX_SEQ_LEN) for p in prompts]


def offload_text_encoders(pipe):
    # offload text encoders to save vram during image generation
    if getattr(pipe, "text_encoder", None) is not None:
        pipe.text_encoder.to("cpu")
    if getattr(pipe, "text_encoder_2", None) is not None:
        pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()


def load_models_and_levels(diamond_dir, base_seed, device, dtype):
    attach_diamond_src(diamond_dir)
    from diffusers import FluxPipeline
    from utils.flux_helpers import prepare_latents

    detector = build_detector(str(device), diamond_dir=diamond_dir)
    pipe = FluxPipeline.from_pretrained(FLUX_MODEL_ID, torch_dtype=dtype, local_files_only=True).to(device)
    pipe.enable_vae_tiling()

    sample_latent, _ = prepare_latents(pipe, base_seed, IMAGE_HEIGHT, IMAGE_WIDTH, device, dtype)
    levels_8 = build_noise_levels(pipe, sample_latent, num_levels=STEP_BUDGET, device=device)
    levels_20 = build_noise_levels(pipe, sample_latent, num_levels=NUM_NOISE_LEVELS, device=device)
    return pipe, detector, levels_8, levels_20


@torch.no_grad()
def evaluate_prompts(
    pipe,
    detector,
    prompts,
    encoded_prompts,
    route,
    levels,
    base_seed,
    device,
    dtype,
    pairs_dir=None,
    baseline_panels=None,
    max_pairs=100,
):
    from utils.flux_helpers import decode_latents, prepare_latents
    from utils.images import tensor_to_uint8
    from utils.seed import set_seed

    scores = []
    panels = {}
    raw_images = {}

    for idx, _ in enumerate(prompts):
        seed = base_seed + idx
        set_seed(seed)
        prompt_embeds, pooled_prompt_embeds, text_ids = encoded_prompts[idx]
        latent_init, latent_ids = prepare_latents(pipe, seed, IMAGE_HEIGHT, IMAGE_WIDTH, device, dtype)

        latent_out = generate_along_route(
            pipe, prompt_embeds, pooled_prompt_embeds, text_ids,
            latent_init, latent_ids, levels=levels, route=route,
            device=device, dtype=dtype, rewind_seed=seed + REWIND_SEED_OFFSET,
        )
        img_np = tensor_to_uint8(decode_latents(pipe, latent_out, IMAGE_HEIGHT, IMAGE_WIDTH))
        mask_np = detector.predict_mask_from_uint8(img_np)
        scores.append(float((mask_np >= ARTIFACT_THRESHOLD).mean() * 100.0))

        if idx < max_pairs and (baseline_panels is None or pairs_dir is not None):
            overlay_rgb = cv2.cvtColor(detector.overlay_from_uint8(img_np), cv2.COLOR_BGR2RGB)
            pair_half = np.concatenate([img_np, overlay_rgb], axis=1)
            if baseline_panels is None:
                panels[idx] = pair_half
                raw_images[idx] = img_np
            elif idx in baseline_panels:
                full_panel = np.concatenate([baseline_panels[idx], pair_half], axis=1)
                Image.fromarray(full_panel).save(os.path.join(pairs_dir, f"{idx:03d}_baseline_vs_route.png"))
                raw_images[idx] = img_np

    return float(np.mean(scores)), panels, raw_images


def save_16_visuals(num_prompts, base_panels, best_panels, base_imgs, best_imgs, pairs_16_dir, images_16_dir):
    if base_panels is None or best_panels is None:
        return
    for idx in range(num_prompts):
        if idx in base_panels and idx in best_panels:
            full_panel = np.concatenate([base_panels[idx], best_panels[idx]], axis=1)
            Image.fromarray(full_panel).save(os.path.join(pairs_16_dir, f"{idx:03d}_baseline_vs_route.png"))
        if base_imgs is not None and idx in base_imgs:
            Image.fromarray(base_imgs[idx]).save(os.path.join(images_16_dir, f"{idx:03d}_baseline.png"))
        if best_imgs is not None and idx in best_imgs:
            Image.fromarray(best_imgs[idx]).save(os.path.join(images_16_dir, f"{idx:03d}_route.png"))


def run_validation_16(
    pipe, detector, prompts_16, encoded_16, top_routes,
    levels_8, levels_20, base_seed, device, dtype, out_dir, cache, cache_path,
):
    pairs_16_dir = os.path.join(out_dir, "pairs_16")
    images_16_dir = os.path.join(out_dir, "images_16")

    if "baseline_16" in cache and len(os.listdir(pairs_16_dir)) >= len(prompts_16):
        base_16_score = cache["baseline_16"]
        base_16_panels, base_16_imgs = None, None
    else:
        base_16_score, base_16_panels, base_16_imgs = evaluate_prompts(
            pipe, detector, prompts_16, encoded_16, [1] * STEP_BUDGET,
            levels_8, base_seed, device, dtype, max_pairs=len(prompts_16),
        )
        cache["baseline_16"] = base_16_score
        save_json(cache_path, cache)

    results_16 = []
    best_16_panels, best_16_imgs = None, None
    best_16_score = float("inf")

    for route in top_routes:
        key = f"16:{json.dumps(route)}"
        if key in cache and base_16_panels is None:
            score = cache[key]
        else:
            pairs_limit = len(prompts_16) if base_16_panels is not None else 0
            score, route_16_panels, route_16_imgs = evaluate_prompts(
                pipe, detector, prompts_16, encoded_16, route,
                levels_20, base_seed, device, dtype, max_pairs=pairs_limit,
            )
            cache[key] = score
            save_json(cache_path, cache)
            if base_16_panels is not None and score < best_16_score:
                best_16_score = score
                best_16_panels = route_16_panels
                best_16_imgs = route_16_imgs
        results_16.append({"route": route, "score": score})

    save_16_visuals(len(prompts_16), base_16_panels, best_16_panels, base_16_imgs, best_16_imgs, pairs_16_dir, images_16_dir)
    results_16.sort(key=lambda r: r["score"])
    return base_16_score, results_16, results_16[0]["route"]


def run_validation_100(
    pipe, detector, prompts_100, encoded_100, best_route,
    levels_8, levels_20, seed_100, max_pairs, device, dtype, out_dir, cache, cache_path,
):
    pairs_dir = os.path.join(out_dir, "pairs")
    images_dir = os.path.join(out_dir, "images")

    base_100_score, base_panels, base_100_imgs = evaluate_prompts(
        pipe, detector, prompts_100, encoded_100, [1] * STEP_BUDGET,
        levels_8, seed_100, device, dtype, max_pairs=max_pairs,
    )
    cache["baseline_100"] = base_100_score
    save_json(cache_path, cache)

    best_100_score, _, best_100_imgs = evaluate_prompts(
        pipe, detector, prompts_100, encoded_100, best_route,
        levels_20, seed_100, device, dtype, pairs_dir=pairs_dir,
        baseline_panels=base_panels, max_pairs=max_pairs,
    )
    for idx, img_np in base_100_imgs.items():
        Image.fromarray(img_np).save(os.path.join(images_dir, f"{idx:03d}_baseline.png"))
    for idx, img_np in best_100_imgs.items():
        Image.fromarray(img_np).save(os.path.join(images_dir, f"{idx:03d}_route.png"))

    cache[f"100:{json.dumps(best_route)}"] = best_100_score
    save_json(cache_path, cache)
    return base_100_score, best_100_score


def format_step6_summary(base_16_score, results_16, best_route, base_100_score, best_100_score):
    lines = [f"Validation on 16 new prompts (baseline=[1]*8: {base_16_score:.4f}%):"]
    for i, item in enumerate(results_16, start=1):
        lines.append(f"  {i}. {item['score']:.4f}% | {item['route']}")
    lines.extend([
        "",
        "Final comparison on 100 new prompts:",
        f"  Baseline ([1]*8): {base_100_score:.4f}%",
        f"  Best route {best_route}: {best_100_score:.4f}%",
    ])
    return "\n".join(lines)


def main():
    args = parse_args()
    prompts_16, prompts_100 = load_validation_prompts(args.prompts_file)
    if len(prompts_16) != 16:
        raise ValueError(f"expected 16 prompts in prompts_16, got {len(prompts_16)}")
    if len(prompts_100) != 100:
        raise ValueError(f"expected 100 prompts in prompts_100, got {len(prompts_100)}")

    if args.test_only:
        if os.path.exists(args.step5_results):
            top_routes = load_top_routes(args.step5_results)
            for route in top_routes:
                validate_route(route, max_idx=NUM_NOISE_LEVELS)
            print(f"Test OK: 16 + 100 prompts and {len(top_routes)} routes validated.")
        else:
            print(f"Test OK: 16 + 100 prompts loaded (waiting for {args.step5_results}).")
        return

    top_routes = load_top_routes(args.step5_results)
    for route in top_routes:
        validate_route(route, max_idx=NUM_NOISE_LEVELS)

    for sub in ("pairs_16", "images_16", "pairs", "images"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

    cache_path = os.path.join(args.out_dir, "step6_cache.json")
    cache = {k: float(v) for k, v in load_json(cache_path, default={}).items()}

    device, dtype = torch.device("cuda"), torch.bfloat16
    pipe, detector, levels_8, levels_20 = load_models_and_levels(args.diamond_dir, args.base_seed, device, dtype)
    encoded_16 = precompute_embeddings(pipe, prompts_16, device, dtype)
    encoded_100 = precompute_embeddings(pipe, prompts_100, device, dtype)
    offload_text_encoders(pipe)

    base_16_score, results_16, best_route = run_validation_16(
        pipe, detector, prompts_16, encoded_16, top_routes,
        levels_8, levels_20, args.base_seed, device, dtype, args.out_dir, cache, cache_path,
    )
    base_100_score, best_100_score = run_validation_100(
        pipe, detector, prompts_100, encoded_100, best_route,
        levels_8, levels_20, args.base_seed + VAL_SEED_OFFSET, args.max_pairs,
        device, dtype, args.out_dir, cache, cache_path,
    )

    summary_txt = format_step6_summary(base_16_score, results_16, best_route, base_100_score, best_100_score)
    print("\n" + summary_txt)
    with open(os.path.join(args.out_dir, "summary_step6.txt"), "w", encoding="utf-8") as f:
        f.write(summary_txt + "\n")
    save_json(
        os.path.join(args.out_dir, "results_step6.json"),
        {
            "baseline_16": base_16_score,
            "top_routes_16": results_16,
            "best_route": best_route,
            "baseline_100": base_100_score,
            "best_route_100": best_100_score,
        },
    )
    print("Saved Step 6 results to:", args.out_dir)


if __name__ == "__main__":
    main()
