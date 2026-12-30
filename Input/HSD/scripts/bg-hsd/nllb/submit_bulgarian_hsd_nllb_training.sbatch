#!/bin/bash
#SBATCH --job-name=bg-hsd-nllb-train
#SBATCH --partition=gpu-medium
#SBATCH --time=8:00:00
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
cd "${SLURM_SUBMIT_DIR:?Submit from the directory containing both scripts}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT/runs}"
OPUS_RUNS="${OPUS_RUNS:-$PROJECT/runs/bulgarian_hsd_notebook_training_v1/HSD/bg/opus}"
DATA_DIR="$PROJECT/data/HSD/bg/opus_nllb_shared_v1"
export HF_HOME="$PROJECT/runs/huggingface_cache"
export DISABLE_SAFETENSORS_CONVERSION=true
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
COMMON=(train_bulgarian_hsd_nllb.py --data-dir "$DATA_DIR" --opus-runs "$OPUS_RUNS" --output-root "$OUTPUT_ROOT")
RESTART=()
if [[ $# -eq 1 && "$1" == --restart-incomplete ]]; then
    RESTART=(--restart-incomplete)
elif [[ $# -ne 0 ]]; then
    echo 'Usage: sbatch submit_bulgarian_hsd_nllb_training.sbatch [--restart-incomplete]' >&2
    exit 2
fi
"$PYTHON" -u "${COMMON[@]}" --mode check
for SEED in 42 123 456; do
    echo "Starting NLLB seed $SEED at $(date --iso-8601=seconds)"
    srun "$PYTHON" -u "${COMMON[@]}" --seed "$SEED" "${RESTART[@]}"
done
"$PYTHON" -u "${COMMON[@]}" --mode compare
