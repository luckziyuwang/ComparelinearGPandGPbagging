#!/bin/bash

#SBATCH --job-name=gp-diagnostics
#SBATCH --partition=sooner_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module purge
module load Python/3.13.5-GCCcore-14.3.0
source .venv/bin/activate

python diagnose_bagging.py
