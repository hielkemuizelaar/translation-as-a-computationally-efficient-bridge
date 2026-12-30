#!/bin/bash
#SBATCH --job-name=sa-nllb
#SBATCH --partition=gpu-medium
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:GRIDV10032g:1
#SBATCH --array=0-11%3
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
shard=0
case "${SLURM_ARRAY_TASK_ID:?}" in
    0) lang=bg ;;
    1) lang=it ;;
    2) lang=ru ;;
    3) lang=nl ;;
    4|5|6|7|8|9|10|11) lang=ch; shard=$((SLURM_ARRAY_TASK_ID-4)) ;;
    *) echo "Expected array index 0-11" >&2; exit 2 ;;
esac
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
PYTHON="${TRANSLATION_PYTHON:-${SA_PYTHON:-$HOME/scriptie-310/bin/python3.10}}"
SCRIPT="${SLURM_SUBMIT_DIR:?}/translate_sa_nllb.py"
export HF_HOME="$PROJECT/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
args=(--project "$PROJECT" --lang "$lang" --shard "$shard")
if [[ -n "${SA_OUTPUT:-}" ]]; then
    args+=(--output "$SA_OUTPUT")
fi

# This job has one task; run it in the batch step so USR1 can be forwarded.
"$PYTHON" -u "$SCRIPT" "${args[@]}" &
pid=$!
trap 'kill -USR1 "$pid" 2>/dev/null || true' USR1
trap 'kill -TERM "$pid" 2>/dev/null || true' TERM
while true; do
    rc=0
    wait "$pid" || rc=$?
    if kill -0 "$pid" 2>/dev/null; then
        continue
    fi
    break
done
if [[ $rc -eq 75 ]]; then
    echo "Checkpoint saved. Resubmit array task ${SLURM_ARRAY_TASK_ID} to continue."
fi
exit "$rc"
