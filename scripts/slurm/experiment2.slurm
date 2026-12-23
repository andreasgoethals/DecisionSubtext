#!/bin/bash -l
#SBATCH --job-name=decisionsubtext-experiment2
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%A_%a-%j.log
#SBATCH --error=slurm-%x-%A_%a-%j.log
# Select the account and unique DATA log path at submission. No implicit checkout activation.
set -euo pipefail
[[ "${SLURM_CLUSTER_NAME:-}" == mindwell && -n "${SLURM_JOB_ID:-}" ]] || { echo "Mindwell allocation required" >&2; exit 2; }
export DECISIONSUBTEXT_OUTPUT_ROOT="${DECISIONSUBTEXT_OUTPUT_ROOT:?Select persistent DecisionSubtext GPFS PROJECT storage}"
[[ "$DECISIONSUBTEXT_OUTPUT_ROOT" == /gpfs1/project/*/DecisionSubtext/output && "$DECISIONSUBTEXT_OUTPUT_ROOT" != *..* ]] || { echo "Refusing unverified output root" >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
MODE="${1:?Usage: sbatch experiment2.slurm wine-stress | pilot | DATASET FOLD CELL}"
if [[ "$MODE" == wine-stress ]]; then
    ARGS=(--wine-stress --execute)
elif [[ "$MODE" == pilot ]]; then
    ARGS=(--pilot --execute)
    if [[ -n "${2:-}" ]]; then ARGS+=(--task-type "$2"); fi
    if [[ -n "${3:-}" ]]; then ARGS+=(--cell "$3"); fi
else
    FOLD="${2:?Outer fold 0-4}"
    CELL="${3:?Cell head_only | lora_only | lora_head}"
    case "$CELL" in head_only|lora_only|lora_head) ;; *) echo "Unknown cell: $CELL" >&2; exit 2 ;; esac
    ARGS=(--dataset "$MODE" --fold "$FOLD" --cell "$CELL" --execute)
fi
if [[ "$MODE" != wine-stress ]]; then
    case "${4:-}" in
        "") ;;
        0|1|2) ARGS+=(--part "$4") ;;
        array)
            case "${SLURM_ARRAY_TASK_ID:-}" in
                0|1|2) ARGS+=(--part "$SLURM_ARRAY_TASK_ID") ;;
                *) echo 'Submit array mode with --array=0-2' >&2; exit 2 ;;
            esac ;;
        finalize) ARGS+=(--finalize-only) ;;
        *) echo "Choose part 0, 1, 2, array or finalize" >&2; exit 2 ;;
    esac
fi

if [[ "${4:-}" == finalize ]]; then
    [[ "$MODE" != wine-stress && "${SLURM_JOB_PARTITION:-}" == batch_graniterapids ]] || { echo 'Finalization requires a CPU allocation' >&2; exit 2; }
else
    [[ "${SLURM_JOB_PARTITION:-}" == gpu_b200 ]] || { echo 'Training requires B200' >&2; exit 2; }
fi
# The installed DecisionLift distribution excludes its study deployment adapter.
# Preview is offline and never invokes the executable. Keep activation disabled until reviewed.
if [[ "${DECISIONSUBTEXT_PREVIEW:-}" == 1 ]]; then
    printf '%q ' python -m decisionsubtext.adaptation "${ARGS[@]}"
    printf '\n'
    exit 0
fi
echo 'Blocked pending a reviewed DecisionLift runner, storage and image contract' >&2
exit 2
