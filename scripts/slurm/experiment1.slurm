#!/bin/bash -l
#SBATCH --job-name=decisionsubtext-experiment1
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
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

[[ "${SLURM_JOB_PARTITION:-}" == gpu_b200 ]] || { echo 'Extraction requires B200' >&2; exit 2; }
DATASET="${1:?Pass dataset}"
ARGS=(--dataset "$DATASET" --execute)
if [[ "${4:-}" == pilot ]]; then
    ARGS+=(--pilot)
elif [[ -n "${4:-}" ]]; then
    ARGS+=(--limit "$4")  # development only, no qualification receipt
fi
# The installed DecisionLift distribution excludes its study deployment adapter.
# Preview is offline and never invokes the executable. Keep activation disabled until reviewed.
if [[ "${DECISIONSUBTEXT_PREVIEW:-}" == 1 ]]; then
    printf '%q ' python -m decisionsubtext.hidden_states "${ARGS[@]}"
    printf '\n'
    exit 0
fi
echo 'Blocked pending a reviewed DecisionLift runner, storage and image contract' >&2
exit 2
