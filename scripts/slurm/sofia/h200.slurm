#!/bin/bash -l
#SBATCH --job-name=dst-h200-check
#SBATCH --partition=zen4_h200
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-gpu=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:10:00
#SBATCH --output=dst-%x-%A_%a-%j.log
# Supply the awarded account and pre-existing log directory at submission.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the frozen DecisionSubtext checkout}"
exec bash scripts/slurm/sofia/probe.sh h200-check "$@"
