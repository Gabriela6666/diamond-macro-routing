#!/bin/bash
#SBATCH --job-name=diamond-macro-step
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm_step_%j.out
#SBATCH --error=outputs/slurm_step_%j.err
#
# Usage: sbatch -p <partition> slurm/run_step.sbatch 5
# Fast queue: sbatch -p <partition> --qos=fast slurm/run_step.sbatch 5
# Optional: #SBATCH -A <grant_id>

set -euo pipefail

STEP_NUM="${1:?Pass step number (1-7), e.g.: sbatch slurm/run_step.sbatch 5}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p outputs

if [ -n "${CONDA_SH:-}" ] && [ -n "${CONDA_ENV:-}" ]; then
    source "${CONDA_SH}"
    conda activate "${CONDA_ENV}"
elif [ -n "${VENV_PATH:-}" ] && [ -f "${VENV_PATH}/bin/activate" ]; then
    source "${VENV_PATH}/bin/activate"
elif [ -f ".venv/bin/activate" ]; then
    source ".venv/bin/activate"
fi

# Offline compute nodes + CUDA allocator settings
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Optional: point to shared HuggingFace cache or local FLUX weights
# export HF_HOME="/path/to/huggingface"
# export FLUX_MODEL_PATH="/path/to/FLUX.1-schnell"

python -u run_pipeline.py --step "${STEP_NUM}"
