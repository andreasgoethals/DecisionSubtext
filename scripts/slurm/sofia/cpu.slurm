#!/bin/bash -l
#SBATCH --job-name=dst-cpu
#SBATCH --partition=zen5_dense
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:10:00
#SBATCH --output=dst-%x-%A_%a-%j.log
# Submit only the line that `decisionsubtext.experiment0 sofia render STAGE` prints.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the frozen DecisionSubtext checkout}"
exec bash scripts/slurm/sofia/run.sh cpu "$@"
