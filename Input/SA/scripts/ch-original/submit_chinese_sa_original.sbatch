#!/bin/bash
#SBATCH --job-name=ch-original
#SBATCH --partition=gpu-medium
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: sbatch submit_chinese_sa_original.sbatch SEED [--restart-incomplete]' >&2
    exit 2
fi
CONDITION=original
SEED="$1"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'Seed must be a nonnegative integer'; exit 2; }
EXTRA_ARGS=()
if [[ $# -eq 2 ]]; then
    [[ "$2" = --restart-incomplete ]] || { echo 'Unknown second argument'; exit 2; }
    EXTRA_ARGS+=("$2")
fi
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
DATA_DIR="$PROJECT/data/SA/ch/markerless_paired_filtered_v1"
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
srun "$PYTHON" -u "$SCRIPT_DIR/train_chinese_sa_original.py" \
    --condition "$CONDITION" --seed "$SEED" \
    --data-dir "$DATA_DIR" --output-root "$OUTPUT_ROOT" "${EXTRA_ARGS[@]}"
echo "Finished: $(date --iso-8601=seconds)"
