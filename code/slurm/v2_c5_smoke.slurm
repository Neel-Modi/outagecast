#!/bin/bash
#SBATCH --job-name=v2_c5_smoke
#SBATCH --account=YOUR_ACCOUNT-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:35:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2: smoke run of every C5/C6 runner (10% of counties or 1 epoch) before the full model chain starts.
bash /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_c5_smoke.sh
