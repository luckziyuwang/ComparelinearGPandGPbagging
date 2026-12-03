#!/bin/bash

#SBATCH --job-name=gp-pilot
#SBATCH --partition=sooner_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

#Move to the project directory
cd "$SLURM_SUBMIT_DIR"

echo "Starting experiment on $(hostname)"
echo "Start time: $(date)"

# Load Python and activate the project environment
module purge
module load Python/3.13.5-GCCcore-14.3.0
source .venv/bin/activate

echo "Python version:"
python --version

echo "Running pilot experiment..."

python experiment.py

echo "End time: $(date)"
