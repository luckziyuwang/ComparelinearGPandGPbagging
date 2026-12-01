#!/bin/bash

#SBATCH --job-name=gp-full-experiment
#SBATCH --partition=sooner_test
#SBATCH --array=0-299%10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

# Start in the project directory
cd "$SLURM_SUBMIT_DIR"

echo "========================="
echo "GP experiment task starting"
echo "Array job ID: $SLURM_ARRAY_JOB_ID"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Compute node: $(hostname)"
echo "Start time: $(date)"
echo "========================="

# Load the same Python environment used by the successful pilot
module purge
module load Python/3.13.5-GCCcore-14.3.0

source .venv/bin/activate

echo "Python version:"
python --version

echo "Running experiment configuration..."

python run_array_task.py "$SLURM_ARRAY_TASK_ID"

echo "========================="
echo "Task completed successfully"
echo "End time: $(date)"
echo "========================="
