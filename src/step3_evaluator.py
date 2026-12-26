import argparse
import json
import os
import time

import numpy as np
import torch

from diamond_env import (
    ARTIFACT_THRESHOLD,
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
from helpers.io import load_json, load_step1_prompts_and_seeds, save_json
from helpers.trajectory import build_noise_levels, generate_along_route

DEFAULT_PROMPT_INDICES = list(range(6, 22))
SEED_OFFSETS = (0, 1000)
REWIND_SEED_OFFSET = 100


class RouteEvaluator:
    def __init__(
        self,
        diamond_dir=None,
        step1_script=None,
        cache_path=os.path.join(DEFAULT_OUTPUTS_DIR, "step3", "route_cache.json"),
        prompt_indices=None,
        num_levels=NUM_NOISE_LEVELS,
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH,
        max_seq_len=MAX_SEQ_LEN,
        device="cuda",
        dtype=torch.bfloat16,
        artifact_threshold=ARTIFACT_THRESHOLD,
    ):
        attach_diamond_src(diamond_dir)
        from diffusers import FluxPipeline
        from utils.flux_helpers import encode_prompt, prepare_latents
        from utils.seed import set_seed

        self.device = torch.device(device)
        self.dtype = dtype
        self.height = height
        self.width = width
        self.num_levels = num_levels
        self.max_seq_len = max_seq_len
        self.artifact_threshold = artifact_threshold
        self.cache_path = cache_path

        raw_cache = load_json(self.cache_path)
        self.cache = {tuple(json.loads(k)): float(v) for k, v in raw_cache.items()}

        all_cases = load_step1_prompts_and_seeds(step1_script)
        indices = prompt_indices if prompt_indices is not None else DEFAULT_PROMPT_INDICES
        if len(indices) != 16:
            raise ValueError(f"expected 16 prompts, got {len(indices)}")
        self.selected_cases = [all_cases[i] for i in indices]

        print("[Evaluator] Loading DIAMOND artifact detector...")
        self.detector = build_detector(str(self.device), diamond_dir=diamond_dir)

        print("[Evaluator] Loading FLUX.1-schnell (offline)...")
        self.pipe = FluxPipeline.from_pretrained(FLUX_MODEL_ID, torch_dtype=self.dtype, local_files_only=True).to(self.device)
        self.pipe.enable_vae_tiling()

        print("[Evaluator] Precomputing prompt embeddings and initial latents (16 prompts x 2 seeds)...")
        self.prepared_items = []
        self.levels_20 = None
        self.levels_8 = None

        with torch.no_grad():
            for tag, prompt, base_seed in self.selected_cases:
                prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt(
                    self.pipe, prompt, self.device, self.dtype, max_sequence_length=self.max_seq_len
                )
                for seed_offset in SEED_OFFSETS:
                    seed = base_seed + seed_offset
                    set_seed(seed)
                    latent_init, latent_ids = prepare_latents(
                        self.pipe, seed, self.height, self.width, self.device, self.dtype
                    )
                    if self.levels_20 is None:
                        self.levels_20 = build_noise_levels(self.pipe, latent_init, num_levels=self.num_levels, device=self.device)
                        self.levels_8 = build_noise_levels(self.pipe, latent_init, num_levels=STEP_BUDGET, device=self.device)
                    self.prepared_items.append({
                        "tag": tag,
                        "seed": seed,
                        "rewind_seed": seed + REWIND_SEED_OFFSET,
                        "prompt_embeds": prompt_embeds,
                        "pooled_prompt_embeds": pooled_prompt_embeds,
                        "text_ids": text_ids,
                        "latent_init": latent_init,
                        "latent_ids": latent_ids,
                    })
        print(f"[Evaluator] Ready. Loaded {len(self.cache)} cached routes.")

    @torch.no_grad()
    def evaluate_route(self, route, use_baseline_8_levels=False):
        from utils.flux_helpers import decode_latents
        from utils.images import tensor_to_uint8

        cache_key = (0,) if use_baseline_8_levels else tuple(route)
        label = "BASELINE_8" if use_baseline_8_levels else str(list(route))

        if cache_key in self.cache:
            print(f"[CACHE HIT] route={label} -> {self.cache[cache_key]:.4f}%")
            return self.cache[cache_key]

        levels = self.levels_8 if use_baseline_8_levels else self.levels_20
        t0 = time.time()
        error_percentages = []

        for item in self.prepared_items:
            latent_out = generate_along_route(
                self.pipe,
                item["prompt_embeds"],
                item["pooled_prompt_embeds"],
                item["text_ids"],
                item["latent_init"],
                item["latent_ids"],
                levels=levels,
                route=list(route),
                device=self.device,
                dtype=self.dtype,
                rewind_seed=item["rewind_seed"],
            )
            img_np = tensor_to_uint8(decode_latents(self.pipe, latent_out, self.height, self.width))
            mask_np = self.detector.predict_mask_from_uint8(img_np)
            err_pct = float((mask_np >= self.artifact_threshold).mean() * 100.0)
            error_percentages.append(err_pct)

        mean_err = float(np.mean(error_percentages))
        self.cache[cache_key] = mean_err
        save_json(self.cache_path, {json.dumps(list(k)): v for k, v in self.cache.items()})

        elapsed = time.time() - t0
        print(f"[EVAL] route={label} -> {mean_err:.4f}% artifact pixels ({elapsed:.1f}s)")
        return mean_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None, help="Path to cloned DIAMOND repository")
    parser.add_argument("--cache-path", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step3", "route_cache.json"))
    parser.add_argument("--test-only", action="store_true", help="Verify prompt loading without GPU")
    args = parser.parse_args()

    if args.test_only:
        cases = load_step1_prompts_and_seeds()
        selected = [cases[i] for i in DEFAULT_PROMPT_INDICES]
        print(f"Test OK: selected {len(selected)} prompts ({len(selected) * 2} images per route).")
        return

    evaluator = RouteEvaluator(diamond_dir=args.diamond_dir, cache_path=args.cache_path)

    score_base = evaluator.evaluate_route([1] * STEP_BUDGET, use_baseline_8_levels=True)
    sample_route = [3, 3, -2, 3, 3, 3, 3, 2, 2]
    score_route = evaluator.evaluate_route(sample_route)
    score_route_cached = evaluator.evaluate_route(sample_route)
    assert score_route == score_route_cached

    print("\nStep 3 evaluation summary:")
    print(f"  Baseline (8 uniform steps): {score_base:.4f}%")
    print(f"  Route {sample_route}: {score_route:.4f}%")


if __name__ == "__main__":
    main()
