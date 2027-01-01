#!/bin/bash
#SBATCH --job-name=v2_c5_lgbm_loc
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=04:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C5.3: LightGBM tune + final on the local feature set.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
python run_gbm.py tune --model lgbm --fs local --trials 30 || exit 1
python run_gbm.py final --model lgbm --fs local || exit 1
echo "RESULT: C5 LGBM LOCAL OK"
