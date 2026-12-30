#!/bin/bash
#SBATCH --job-name=sa-nl-matched
#SBATCH --partition=gpu-medium
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --array=0-5%2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail

conditions=(original opus)
seeds=(42 123 456)
i=${SLURM_ARRAY_TASK_ID:?}
condition=${conditions[i/3]}
seed=${seeds[i%3]}
project="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
python="${TRANSLATION_PYTHON:-${SA_PYTHON:-$HOME/scriptie-310/bin/python3.10}}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="$project/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export DISABLE_SAFETENSORS_CONVERSION=true

args=(--project "$project" --condition "$condition" --seed "$seed" --original-revision "${SA_ORIGINAL_REVISION:-main}")
if [[ -n ${SA_NLLB_RUNS:-} ]]; then args+=(--nllb-runs "$SA_NLLB_RUNS"); fi
if [[ -n ${SA_OUT:-} ]]; then args+=(--out "$SA_OUT"); fi
if [[ ${SA_KEEP_MODEL:-0} == 1 ]]; then args+=(--keep-model); fi
srun "$python" -u "${SLURM_SUBMIT_DIR:?}/train_sa_nl_matched.py" "${args[@]}"
