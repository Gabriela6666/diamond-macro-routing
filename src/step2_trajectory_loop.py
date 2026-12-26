import argparse
import os

import numpy as np
import torch
from PIL import Image

from diamond_env import (
    DEFAULT_OUTPUTS_DIR,
    FLUX_MODEL_ID,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_SEQ_LEN,
    NUM_NOISE_LEVELS,
    REWIND_SEED_OFFSET,
    STEP_BUDGET,
    attach_diamond_src,
)
from helpers.io import load_step1_prompts_and_seeds
from helpers.trajectory import build_noise_levels, generate_along_route, rewind, validate_route

SAMPLE_NONMONOTONIC_ROUTE = [3, 3, -2, 3, 3, 3, 3, 2, 2]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None, help="Path to cloned DIAMOND repository")
    parser.add_argument("--out-dir", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step2"))
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


def test_rewind_variance():
    torch.manual_seed(0)
    x0 = torch.randn(4, 16, 64, 64)
    eps = torch.randn(4, 16, 64, 64)
    s, s_higher = 0.40, 0.75

    x_s = (1.0 - s) * x0 + s * eps
    x_rewound = rewind(x_s, s, s_higher)

    residual_noise = (x_rewound - (1.0 - s_higher) * x0) / s_higher
    measured_std = residual_noise.std().item()
    assert abs(measured_std - 1.0) < 0.02, f"unexpected noise std: {measured_std}"

    validate_route(SAMPLE_NONMONOTONIC_ROUTE, max_idx=NUM_NOISE_LEVELS)
    step1_cases = load_step1_prompts_and_seeds()
    print(f"Test OK: rewind std {measured_std:.4f}, {len(step1_cases)} prompts loaded.")


@torch.no_grad()
def verify_single_prompt(pipe, idx, tag, prompt, seed, out_dir, device, dtype):
    from utils.flux_helpers import decode_latents, encode_prompt, prepare_latents
    from utils.images import tensor_to_uint8
    from utils.seed import set_seed

    set_seed(seed)
    ref_img = pipe(
        prompt=prompt,
        num_inference_steps=STEP_BUDGET,
        guidance_scale=0.0,
        max_sequence_length=MAX_SEQ_LEN,
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH,
        generator=torch.Generator(device).manual_seed(seed),
    ).images[0]
    ref_np = np.array(ref_img)
    pipe_sigmas = [float(s) for s in pipe.scheduler.sigmas.tolist()]

    set_seed(seed)
    prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt(
        pipe, prompt, device, dtype, max_sequence_length=MAX_SEQ_LEN
    )
    latent_init, latent_ids = prepare_latents(pipe, seed, IMAGE_HEIGHT, IMAGE_WIDTH, device, dtype)

    levels_8 = build_noise_levels(pipe, latent_init, num_levels=STEP_BUDGET, device=device)
    if idx == 0:
        print("pipe sigmas:", [round(s, 4) for s in pipe_sigmas])
        print("levels_8:   ", [round(s, 4) for s in levels_8])

    latent_custom_8 = generate_along_route(
        pipe, prompt_embeds, pooled_prompt_embeds, text_ids,
        latent_init, latent_ids, levels=levels_8, route=[1] * STEP_BUDGET,
        device=device, dtype=dtype,
    )
    custom_8_np = tensor_to_uint8(decode_latents(pipe, latent_custom_8, IMAGE_HEIGHT, IMAGE_WIDTH))
    diff_mean = float(np.abs(ref_np.astype(np.float32) - custom_8_np.astype(np.float32)).mean())

    levels_20 = build_noise_levels(pipe, latent_init, num_levels=NUM_NOISE_LEVELS, device=device)
    latent_nonmono = generate_along_route(
        pipe, prompt_embeds, pooled_prompt_embeds, text_ids,
        latent_init, latent_ids, levels=levels_20, route=SAMPLE_NONMONOTONIC_ROUTE,
        device=device, dtype=dtype, rewind_seed=seed + REWIND_SEED_OFFSET,
    )
    nonmono_np = tensor_to_uint8(decode_latents(pipe, latent_nonmono, IMAGE_HEIGHT, IMAGE_WIDTH))

    panel = np.concatenate([ref_np, custom_8_np, nonmono_np], axis=1)
    Image.fromarray(panel).save(os.path.join(out_dir, f"{tag}_verification_panel.png"))
    return diff_mean


@torch.no_grad()
def main():
    args = parse_args()
    if args.test_only:
        test_rewind_variance()
        return

    attach_diamond_src(args.diamond_dir)
    from diffusers import FluxPipeline

    test_cases = load_step1_prompts_and_seeds()
    os.makedirs(args.out_dir, exist_ok=True)
    device, dtype = torch.device("cuda"), torch.bfloat16

    print(f"[1/3] Loading FLUX.1-schnell (offline) for all {len(test_cases)} Step 1 prompts...")
    pipe = FluxPipeline.from_pretrained(FLUX_MODEL_ID, torch_dtype=dtype, local_files_only=True).to(device)
    pipe.enable_vae_tiling()

    diff_values = []
    summary_lines = [
        f"Step 2 Verification across ALL {len(test_cases)} prompts from Step 1 (budget=8 calls, max 3 rewinds)",
        f"Sample 20-level non-monotonic route: {SAMPLE_NONMONOTONIC_ROUTE}",
        "-" * 85,
    ]

    print(f"[2/3] Running reference pipe, custom denoising loop, and non-monotonic route on {len(test_cases)} prompts...")
    for idx, (tag, prompt, seed) in enumerate(test_cases):
        diff_mean = verify_single_prompt(pipe, idx, tag, prompt, seed, args.out_dir, device, dtype)
        diff_values.append(diff_mean)
        line = f"[{tag}] seed={seed} | pipe vs custom denoising loop diff: {diff_mean:.4f} px | {prompt}"
        print(line)
        summary_lines.append(line)

    summary_lines.append("-" * 85)
    summary_lines.append(f"OVERALL MEAN PIXEL DIFF ({len(test_cases)} prompts): {np.mean(diff_values):.4f} px")

    with open(os.path.join(args.out_dir, "summary_step2.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")
    print(f"[3/3] Saved {len(test_cases)} verification panels to:", args.out_dir)


if __name__ == "__main__":
    main()
