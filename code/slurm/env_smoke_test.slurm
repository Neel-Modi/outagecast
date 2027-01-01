#!/bin/bash
#SBATCH --job-name=s00_smoke
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00  # 2 min timed out (job 22770162): imports from /scratch take minutes
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/logs/%x_%j.out

module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/YOUR_ACCOUNT/$USER/envs/ds340w
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
python /scratch/YOUR_ACCOUNT/$USER/code/tools/env_smoke_test.py
