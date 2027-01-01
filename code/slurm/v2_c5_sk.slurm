#!/bin/bash
#SBATCH --job-name=v2_c5_sk
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=04:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C5.2: logistic regression, decision tree, random forest (v1 baselines, local features).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
for m in logreg dtree rf; do python run_baselines.py $m || exit 1; done
echo "RESULT: C5 SK OK"
