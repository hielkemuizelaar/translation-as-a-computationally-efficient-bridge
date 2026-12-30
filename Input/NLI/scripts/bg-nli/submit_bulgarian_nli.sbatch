#!/bin/bash
#SBATCH --job-name=bg-nli
#SBATCH --partition=gpu-medium
#SBATCH --time=2-00:00:00
#SBATCH --array=0-5%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
EXTRA_ARGS=()
if [[ $# -gt 1 ]]; then echo 'Usage: sbatch submit_bulgarian_nli.sbatch [--restart-incomplete]' >&2; exit 2; fi
if [[ $# -eq 1 ]]; then
    [[ "$1" == --restart-incomplete ]] || { echo 'Unknown argument' >&2; exit 2; }
    EXTRA_ARGS+=("$1")
fi
TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit as an array}"
case "$TASK_ID" in
  0) CONDITION=original; SEED=42 ;;
  1) CONDITION=opus; SEED=42 ;;
  2) CONDITION=original; SEED=123 ;;
  3) CONDITION=opus; SEED=123 ;;
  4) CONDITION=original; SEED=456 ;;
  5) CONDITION=opus; SEED=456 ;;
  *) echo "Unknown task ID: $TASK_ID" >&2; exit 2 ;;
esac
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
PYTHON="${TRANSLATION_PYTHON:-$HOME/scriptie-310/bin/python3.10}"
SCRIPT_DIR="${SLURM_SUBMIT_DIR:?Submit from the script directory}"
export HF_HOME="$PROJECT/runs/huggingface_cache"
export DISABLE_SAFETENSORS_CONVERSION=true
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
mkdir -p "$PROJECT/runs" "$HF_HOME"
echo "Condition: $CONDITION | Seed: $SEED | Array task: $TASK_ID | Started: $(date --iso-8601=seconds)"
nvidia-smi
srun "$PYTHON" -u "$SCRIPT_DIR/train_bulgarian_nli.py" \
    --condition "$CONDITION" --seed "$SEED" \
    --data-dir "$PROJECT/data/NLI/bg/paired_filtered_v1" \
    --output-root "$PROJECT/runs" "${EXTRA_ARGS[@]}"
echo "Finished: $(date --iso-8601=seconds)"
