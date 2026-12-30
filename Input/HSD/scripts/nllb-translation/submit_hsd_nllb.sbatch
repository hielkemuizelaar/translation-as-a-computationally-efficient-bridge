#!/bin/bash
#SBATCH --job-name=hsd-nllb
#SBATCH --partition=gpu-medium
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
cd "${SLURM_SUBMIT_DIR:?Submit from the directory containing both scripts}"
export HF_HOME="$PROJECT/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
nvidia-smi
srun "${TRANSLATION_PYTHON:-$HOME/scriptie-310/bin/python3.10}" -u ./translate_hsd_nllb.py \
  --base-dir "$PROJECT/data/HSD" --batch-size 8 "$@"