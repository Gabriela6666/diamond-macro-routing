import argparse
import os

import cv2
import numpy as np
import torch
from PIL import Image

from diamond_env import (
    ARTIFACT_THRESHOLD,
    DEFAULT_OUTPUTS_DIR,
    FLUX_MODEL_ID,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_SEQ_LEN,
    STEP_BUDGET,
    attach_diamond_src,
    build_detector,
)
from helpers.io import load_step1_prompts_and_seeds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None, help="Path to cloned DIAMOND repository")
    parser.add_argument("--out-dir", default=os.path.join(DEFAULT_OUTPUTS_DIR, "step1"))
    parser.add_argument("--test-only", action="store_true", help="Test detector loading on CPU only")
    return parser.parse_args()


def save_case_visuals(out_dir, idx, image, mask_np, overlay_rgb):
    img_np = np.array(image)
    mask_vis = np.stack([(mask_np * 255).astype(np.uint8)] * 3, axis=-1)
    side_by_side = np.concatenate([img_np, mask_vis, overlay_rgb], axis=1)

    image.save(os.path.join(out_dir, f"{idx:02d}_image.png"))
    Image.fromarray(mask_vis).save(os.path.join(out_dir, f"{idx:02d}_mask.png"))
    Image.fromarray(overlay_rgb).save(os.path.join(out_dir, f"{idx:02d}_overlay.png"))
    Image.fromarray(side_by_side).save(os.path.join(out_dir, f"{idx:02d}_side_by_side.png"))


@torch.no_grad()
def run_generation(pipe, detector, cases, out_dir):
    from utils.seed import set_seed

    summary_lines = []
    for idx, (_, prompt, seed) in enumerate(cases):
        set_seed(seed)
        generator = torch.Generator("cuda").manual_seed(seed)
        image = pipe(
            prompt=prompt,
            num_inference_steps=STEP_BUDGET,
            guidance_scale=0.0,
            max_sequence_length=MAX_SEQ_LEN,
            height=IMAGE_HEIGHT,
            width=IMAGE_WIDTH,
            generator=generator,
        ).images[0]

        img_np = np.array(image)
        mask_np = detector.predict_mask_from_uint8(img_np)
        overlay_rgb = cv2.cvtColor(detector.overlay_from_uint8(img_np), cv2.COLOR_BGR2RGB)
        save_case_visuals(out_dir, idx, image, mask_np, overlay_rgb)

        err_pct = float((mask_np >= ARTIFACT_THRESHOLD).mean() * 100.0)
        mean_score = float(mask_np.mean() * 100.0)
        line = f"[{idx:02d}] seed={seed} | pixels>0.5: {err_pct:.2f}% | mean_score: {mean_score:.2f}% | {prompt}"
        print(line)
        summary_lines.append(line)

    return summary_lines


@torch.no_grad()
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = "cpu" if args.test_only else "cuda"
    print(f"[1/3] Loading DIAMOND detector on {device}...")
    detector = build_detector(device, diamond_dir=args.diamond_dir)
    print("Detector loaded.")

    if args.test_only:
        dummy = np.zeros((512, 512, 3), dtype=np.uint8)
        mask = detector.predict_mask_from_uint8(dummy)
        print(f"Test OK: detector mask shape {mask.shape}")
        return

    attach_diamond_src(args.diamond_dir)
    from diffusers import FluxPipeline

    print("[2/3] Loading FLUX.1-schnell from local cache (offline)...")
    pipe = FluxPipeline.from_pretrained(FLUX_MODEL_ID, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    pipe.enable_vae_tiling()

    cases = load_step1_prompts_and_seeds()
    print(f"[3/3] Generating {len(cases)} images ({STEP_BUDGET} steps) and analyzing with detector...")
    summary_lines = run_generation(pipe, detector, cases, args.out_dir)

    with open(os.path.join(args.out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")
    print("Saved Step 1 outputs to:", args.out_dir)


if __name__ == "__main__":
    main()
