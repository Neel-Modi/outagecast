#!/bin/bash
#SBATCH --job-name=v2_c5_tabnn
#SBATCH --account=YOUR_ACCOUNT-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=04:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
#SBATCH --gpus-per-node=1
# v2 C5.3: MLP and TabM on GPU.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
python run_tabnn.py --model mlp || exit 1
python run_tabnn.py --model tabm || exit 1
echo "RESULT: C5 TABNN OK"
