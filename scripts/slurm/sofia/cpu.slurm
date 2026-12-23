#!/bin/bash -l
#SBATCH --job-name=dst-cpu-check
#SBATCH --partition=zen5_dense
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=dst-%x-%A_%a-%j.log
# Supply the awarded account and pre-existing log directory at submission.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the frozen DecisionSubtext checkout}"
exec bash scripts/slurm/sofia/probe.sh cpu-check "$@"
