#!/bin/bash
#SBATCH --job-name=nli-nllb
#SBATCH --partition=gpu-medium
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --array=1-4
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
case "${SLURM_ARRAY_TASK_ID:?}" in
    1) langs=(ch) ;;
    2) langs=(bg) ;;
    3) langs=(ru) ;;
    4) langs=(it nl) ;;
    *) echo "Expected array index 1-4" >&2; exit 2 ;;
esac
PROJECT="${TRANSLATION_PROJECT:-${PROJECT_DIR:-$HOME/giulia-translation}}"
PYTHON="${TRANSLATION_PYTHON:-${NLI_PYTHON:-$HOME/scriptie-310/bin/python3.10}}"
SCRIPT="${SLURM_SUBMIT_DIR:?}/translate_nli_nllb.py"
export HF_HOME="$PROJECT/runs/huggingface_cache"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
args=(--project "$PROJECT" --languages "${langs[@]}")
if [[ -n "${NLI_OUTPUT:-}" ]]; then
    args+=(--output "$NLI_OUTPUT")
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
