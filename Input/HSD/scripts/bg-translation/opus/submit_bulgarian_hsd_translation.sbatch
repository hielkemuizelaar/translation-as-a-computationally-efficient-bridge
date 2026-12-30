#!/bin/bash
#SBATCH --job-name=bg-hsd-translate
#SBATCH --partition=gpu-medium
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
PYTHON="${TRANSLATION_PYTHON:-$HOME/scriptie-310/bin/python3.10}"
SCRIPT_DIR="${SLURM_SUBMIT_DIR:?Submit from the directory containing both scripts}"
export HF_HOME="$PROJECT/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export DISABLE_SAFETENSORS_CONVERSION=true
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME"
cd "$SCRIPT_DIR"
echo "Started: $(date --iso-8601=seconds)"
nvidia-smi
srun "$PYTHON" -u "$SCRIPT_DIR/translate_bulgarian_hsd.py" \
    --source-dir "$PROJECT/data/HSD/bg/bg_hsd_opus_input_v1" \
    --output-dir "$PROJECT/data/HSD/bg/bg_hsd_opus_translated_v1" \
    --batch-size 16
