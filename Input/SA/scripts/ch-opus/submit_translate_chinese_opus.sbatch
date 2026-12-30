#!/bin/bash
#SBATCH --job-name=ch-opus-mt
#SBATCH --partition=gpu-medium
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
PROJECT="${TRANSLATION_PROJECT:-$HOME/giulia-translation}"
PYTHON="${TRANSLATION_PYTHON:-$HOME/scriptie-310/bin/python}"
SCRIPT_DIR="${SLURM_SUBMIT_DIR:?Submit from the directory containing the translation script}"
DATA_DIR="$PROJECT/data/SA/ch"
SOURCE="$DATA_DIR/markerless_source_v1/opus_source_v1.csv"
MODE=${1:-benchmark}
if [[ "$MODE" != benchmark && "$MODE" != full ]]; then
  echo 'Usage: sbatch submit_translate_chinese_opus.sbatch benchmark|full' >&2
  exit 2
fi
export HF_HOME="$PROJECT/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
echo "Mode: $MODE | Start: $(date -Is) | Host: $(hostname)"
if [[ ! -f "$SOURCE" ]]; then
  echo "Source export not found: $SOURCE" >&2
  exit 1
fi
nvidia-smi
"$PYTHON" "$SCRIPT_DIR/translate_chinese_opus.py" \
  --mode "$MODE" --source "$SOURCE" --output "$DATA_DIR/opus_markerless_v1"

echo "Finished: $(date -Is)"
