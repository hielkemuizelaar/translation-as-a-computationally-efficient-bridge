#!/bin/bash
#SBATCH --job-name=bg-original
#SBATCH --partition=gpu-medium
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: sbatch submit_bulgarian_sa_original.sbatch SEED [--restart-incomplete]' >&2
    exit 2
fi
CONDITION=original
SEED="$1"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'Invalid seed'; exit 2; }
EXTRA_ARGS=()
if [[ $# -eq 2 ]]; then
    [[ "$2" = --restart-incomplete ]] || { echo 'Unknown argument'; exit 2; }
    EXTRA_ARGS+=("$2")
fi
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
DATA_DIR="$PROJECT/data/SA/bg/paired_grouped_v1"
OUTPUT_ROOT="$PROJECT/runs"
PYTHON="${TRANSLATION_PYTHON:-$HOME/scriptie-310/bin/python3.10}"
SCRIPT_DIR="${SLURM_SUBMIT_DIR:?Submit from the directory containing both scripts}"
export HF_HOME="$PROJECT/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
mkdir -p "$OUTPUT_ROOT" "$HF_HOME"
echo "Condition: $CONDITION | Seed: $SEED | Started: $(date --iso-8601=seconds)"
nvidia-smi
export DISABLE_SAFETENSORS_CONVERSION=true
srun "$PYTHON" -u "$SCRIPT_DIR/train_bulgarian_sa_original.py" \
    --seed "$SEED" \
    --data-dir "$DATA_DIR" --output-root "$OUTPUT_ROOT" "${EXTRA_ARGS[@]}"
echo "Finished: $(date --iso-8601=seconds)"
