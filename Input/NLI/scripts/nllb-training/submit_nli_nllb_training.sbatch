#!/bin/bash
#SBATCH --job-name=nli-nllb-v2
#SBATCH --partition=gpu-medium
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --array=0-14%2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
langs=(nl it ch bg ru)
seeds=(42 123 456)
i=${SLURM_ARRAY_TASK_ID:?}
lang=${langs[i/3]}
seed=${seeds[i%3]}
project="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
python="${TRANSLATION_PYTHON:-${NLI_PYTHON:-$HOME/scriptie-310/bin/python3.10}}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="$project/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export DISABLE_SAFETENSORS_CONVERSION=true
revision_var="NLI_REVISION_${lang^^}"
args=(--project "$project" --lang "$lang" --seed "$seed" --revision "${!revision_var:-${NLI_REVISION:-main}}")
if [[ -n ${NLI_OUT:-} ]]; then args+=(--out "$NLI_OUT"); fi
if [[ ${NLI_KEEP_MODEL:-0} == 1 ]]; then args+=(--keep-model); fi
if [[ ${NLI_CHECK_ONLY:-0} == 1 ]]; then args+=(--check-only); fi
srun "$python" -u "$SLURM_SUBMIT_DIR/train_nli_nllb.py" "${args[@]}"
