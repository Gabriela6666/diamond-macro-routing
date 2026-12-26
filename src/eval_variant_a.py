import argparse
import os

from PIL import Image

from diamond_env import DEFAULT_CONFIGS_DIR, DEFAULT_OUTPUTS_DIR
from helpers.io import load_json
from helpers.metrics import (
    compute_clip_t,
    compute_detector_and_mae,
    compute_image_reward,
    fmt_optional,
    load_detector,
    pick_device,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diamond-dir", default=None, help="Path to cloned DIAMOND repository")
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


def load_image_pairs(images_dir, count):
    base_imgs, route_imgs = [], []
    for i in range(count):
        base_imgs.append(Image.open(os.path.join(images_dir, f"{i:03d}_baseline.png")).convert("RGB"))
        route_imgs.append(Image.open(os.path.join(images_dir, f"{i:03d}_route.png")).convert("RGB"))
    return base_imgs, route_imgs


def format_table(base_clip, route_clip, base_ir, route_ir, det):
    return "\n".join([
        "Method         | CLIP-T | MAF (%) | ImageReward | APR (%) | MAE   | MAE(A) | MAE(NA)",
        "-" * 85,
        f"Baseline       | {base_clip:>6.3f} | {det['base_maf']:>7.3f} | {fmt_optional(base_ir):>11} | {det['base_apr']:>7.3f} |     - |      - |       -",
        f"MACRO-Routing  | {route_clip:>6.3f} | {det['route_maf']:>7.3f} | {fmt_optional(route_ir):>11} | {det['route_apr']:>7.3f} | {det['mae']:>5.3f} | {det['mae_a']:>6.3f} | {det['mae_na']:>7.3f}",
    ])


def main():
    args = parse_args()
    device = pick_device()
    prompts_path = os.path.join(DEFAULT_CONFIGS_DIR, "validation_prompts.json")
    images_dir = os.path.join(DEFAULT_OUTPUTS_DIR, "step6", "images")
    out_dir = os.path.join(DEFAULT_OUTPUTS_DIR, "step7")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "metrics_variant_a.txt")

    prompts = load_json(prompts_path)["prompts_100"]
    if args.test_only:
        print(f"Test OK: {len(prompts)} prompts ready for Step 7 evaluation.")
        return

    base_imgs, route_imgs = load_image_pairs(images_dir, len(prompts))
    print(f"Evaluating {len(prompts)} pairs on {device}...")

    detector = load_detector(device, args.diamond_dir)
    det = compute_detector_and_mae(detector, base_imgs, route_imgs, device)
    base_clip = compute_clip_t(base_imgs, prompts, device)
    route_clip = compute_clip_t(route_imgs, prompts, device)
    base_ir = compute_image_reward(base_imgs, prompts, device)
    route_ir = compute_image_reward(route_imgs, prompts, device)

    table = format_table(base_clip, route_clip, base_ir, route_ir, det)
    print("\n" + table)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print("\nSaved Step 7 results to:", out_path)


if __name__ == "__main__":
    main()
