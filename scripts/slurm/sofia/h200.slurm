#!/bin/bash -l
#SBATCH --job-name=dst-h200
#SBATCH --partition=zen4_h200
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-gpu=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:10:00
#SBATCH --output=dst-%x-%A_%a-%j.log
# Submit only the line that `decisionsubtext.experiment0 sofia render STAGE` prints.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the frozen DecisionSubtext checkout}"
exec bash scripts/slurm/sofia/run.sh h200 "$@"
