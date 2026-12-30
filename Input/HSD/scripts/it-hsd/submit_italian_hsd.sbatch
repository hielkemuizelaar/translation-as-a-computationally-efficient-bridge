#!/bin/bash
#SBATCH --job-name=it-hsd-all
#SBATCH --partition=gpu-medium
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
PYTHON="${TRANSLATION_PYTHON:-$HOME/scriptie-310/bin/python3.10}"
SCRIPT_DIR="${SLURM_SUBMIT_DIR:?Submit from the directory containing both scripts}"
EXTRA_ARGS=()
if [[ $# -gt 1 ]]; then echo 'Usage: sbatch submit_italian_hsd.sbatch [--restart-incomplete]' >&2; exit 2; fi
if [[ $# -eq 1 ]]; then
    [[ "$1" == --restart-incomplete ]] || { echo 'Unknown argument' >&2; exit 2; }
    EXTRA_ARGS+=("$1")
fi
export HF_HOME="$PROJECT/runs/huggingface_cache"
export DISABLE_SAFETENSORS_CONVERSION=true
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME"
cd "$SCRIPT_DIR"
nvidia-smi
DATA_DIR="$PROJECT/data/HSD/it"
if [[ -d "$DATA_DIR/paired_filtered_v1" ]]; then DATA_DIR="$DATA_DIR/paired_filtered_v1"; fi
for SEED in 42 123 456; do
    for CONDITION in original opus; do
        echo "Condition: $CONDITION | Seed: $SEED | Started: $(date --iso-8601=seconds)"
        srun "$PYTHON" -u "$SCRIPT_DIR/train_italian_hsd.py" \
            --condition "$CONDITION" --seed "$SEED" \
            --data-dir "$DATA_DIR" \
            --output-root "$PROJECT/runs" "${EXTRA_ARGS[@]}"
    done
done
echo "All six experiments completed: $(date --iso-8601=seconds)"
