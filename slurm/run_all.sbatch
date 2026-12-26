#!/bin/bash
#SBATCH --job-name=diamond-macro-all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm_%j.out
#SBATCH --error=outputs/slurm_%j.err
#
# Pass GPU partition and grant account on submit or uncomment below:
# #SBATCH -p <partition>
# #SBATCH -A <grant_id>

set -euo pipefail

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

python -u run_pipeline.py --all
