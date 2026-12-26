import argparse
import os
import subprocess
import sys
import urllib.request

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from diamond_env import DETECTOR_MODEL_ID, FLUX_MODEL_ID, resolve_diamond_dir

STEP_SCRIPTS = {
    1: "step1_flux_detector.py",
    2: "step2_trajectory_loop.py",
    3: "step3_evaluator.py",
    4: "step4_manual_routes.py",
    5: "step5_markov_search.py",
    6: "step6_validate_results.py",
    7: "eval_variant_a.py",
    8: "eval_variant_b.py",
}

DETECTOR_URL = (
    "https://github.com/gmum/DIAMOND/releases/download/weights-v1.0/ad_pytorch_model.bin"
)


def setup_diamond(diamond_dir):
    if not os.path.isdir(diamond_dir):
        print(f"Cloning DIAMOND into {diamond_dir}...")
        subprocess.run(
            ["git", "clone", "https://github.com/gmum/DIAMOND.git", diamond_dir],
            check=True,
        )
    else:
        print(f"DIAMOND directory already exists: {diamond_dir}")

    ckpt_dir = os.path.join(diamond_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "ad_pytorch_model.bin")
    if not os.path.isfile(ckpt_path):
        print("Downloading DIAMOND detector weights (ad_pytorch_model.bin)...")
        urllib.request.urlretrieve(DETECTOR_URL, ckpt_path)
        print("Saved checkpoint to:", ckpt_path)
    else:
        print("Detector checkpoint already exists:", ckpt_path)


def cache_models():
    import torch
    from diffusers import FluxPipeline
    from huggingface_hub import login
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    print(f"Caching {DETECTOR_MODEL_ID}...")
    AutoImageProcessor.from_pretrained(DETECTOR_MODEL_ID)
    AutoModelForSemanticSegmentation.from_pretrained(DETECTOR_MODEL_ID)

    print(f"Caching {FLUX_MODEL_ID}...")
    FluxPipeline.from_pretrained(FLUX_MODEL_ID, torch_dtype=torch.bfloat16)
    print("Models cached.")


def run_step(step_num, diamond_dir, test_only):
    script_path = os.path.join(SRC_DIR, STEP_SCRIPTS[step_num])
    cmd = [sys.executable, script_path]
    if diamond_dir:
        cmd.extend(["--diamond-dir", diamond_dir])
    if test_only:
        cmd.append("--test-only")

    print(f"\n=== Running Step {step_num}: {STEP_SCRIPTS[step_num]} ===")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Runner for DIAMOND + MACRO trajectory routing")
    parser.add_argument("--diamond-dir", default=None, help="Path to DIAMOND repository")
    parser.add_argument("--setup-diamond", action="store_true", help="Clone DIAMOND and download detector checkpoint")
    parser.add_argument("--cache-models", action="store_true", help="Pre-download Hugging Face models (uses HF_TOKEN if set)")
    parser.add_argument("--step", type=int, choices=sorted(STEP_SCRIPTS), help="Run a single step (1-8)")
    parser.add_argument("--all", action="store_true", help="Run all steps in order")
    parser.add_argument("--test-only", action="store_true", help="Run quick CPU/logic checks instead of GPU generation")
    args = parser.parse_args()

    resolved_diamond = resolve_diamond_dir(args.diamond_dir)

    if args.setup_diamond:
        setup_diamond(resolved_diamond)

    if args.cache_models:
        cache_models()

    if args.all:
        for step_num in sorted(STEP_SCRIPTS):
            run_step(step_num, args.diamond_dir, args.test_only)
    elif args.step is not None:
        run_step(args.step, args.diamond_dir, args.test_only)
    elif not args.setup_diamond and not args.cache_models:
        parser.print_help()


if __name__ == "__main__":
    main()
