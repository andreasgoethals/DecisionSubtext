#!/bin/bash -l
#SBATCH --job-name=decisionsubtext-experiment2-finalize
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%A_%a-%j.log
#SBATCH --error=slurm-%x-%A_%a-%j.log
# Select the account and unique DATA log path at submission. No implicit checkout activation.
set -euo pipefail
[[ "${SLURM_CLUSTER_NAME:-}" == mindwell && -n "${SLURM_JOB_ID:-}" ]] || { echo "Mindwell allocation required" >&2; exit 2; }
export DECISIONSUBTEXT_OUTPUT_ROOT="${DECISIONSUBTEXT_OUTPUT_ROOT:?Select persistent DecisionSubtext GPFS PROJECT storage}"
[[ "$DECISIONSUBTEXT_OUTPUT_ROOT" == /gpfs1/project/*/DecisionSubtext/output && "$DECISIONSUBTEXT_OUTPUT_ROOT" != *..* ]] || { echo "Refusing unverified output root" >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
[[ $# == 3 ]] || { echo 'Pass DATASET FOLD CELL or pilot TASK_TYPE CELL' >&2; exit 2; }
exec bash "${DECISIONSUBTEXT_ROOT:-${SLURM_SUBMIT_DIR:?}}/scripts/slurm/experiment2.slurm" "$@" finalize
