#!/bin/bash -l
#SBATCH --job-name=decisionsubtext-export
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a-%j.log
#SBATCH --error=slurm-%x-%A_%a-%j.log
# Select the account and unique DATA log path at submission. No implicit checkout activation.
set -euo pipefail
[[ "${SLURM_CLUSTER_NAME:-}" == mindwell && -n "${SLURM_JOB_ID:-}" ]] || { echo "Mindwell allocation required" >&2; exit 2; }
export DECISIONSUBTEXT_OUTPUT_ROOT="${DECISIONSUBTEXT_OUTPUT_ROOT:?Select persistent DecisionSubtext GPFS PROJECT storage}"
[[ "$DECISIONSUBTEXT_OUTPUT_ROOT" == /gpfs1/project/*/DecisionSubtext/output && "$DECISIONSUBTEXT_OUTPUT_ROOT" != *..* ]] || { echo "Refusing unverified output root" >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

[[ "${SLURM_JOB_PARTITION:-}" == batch_graniterapids ]] || { echo 'Export requires CPU' >&2; exit 2; }
STUDY="${1:?Pass experiment1 or experiment2}"
case "$STUDY" in experiment1|experiment2) ;; *) echo "Unknown DecisionSubtext study: $STUDY" >&2; exit 2 ;; esac
ARGS=(--study "$STUDY")
# The installed DecisionLift distribution excludes its study deployment adapter.
# Preview is offline and never invokes the executable. Keep activation disabled until reviewed.
if [[ "${DECISIONSUBTEXT_PREVIEW:-}" == 1 ]]; then
    printf '%q ' python -m decisionsubtext.export "${ARGS[@]}"
    printf '\n'
    exit 0
fi
echo 'Blocked pending a reviewed DecisionLift runner, storage and image contract' >&2
exit 2
