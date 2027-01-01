#!/bin/bash
#SBATCH --job-name=v2_c5_cat
#SBATCH --account=YOUR_ACCOUNT-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=10:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
#SBATCH --gpus-per-node=1
# v2 C5.3: CatBoost on GPU (PRAUC is computed on CPU, about 134 s per trial on 10% of counties in smoke 22805813,
# so 12 trials and a 10 h limit, D-026), tuned on local+nbr, final on both feature sets.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
python run_gbm.py tune --model catboost --fs local+nbr --trials 12 || exit 1
python run_gbm.py final --model catboost --fs local+nbr || exit 1
python run_gbm.py final --model catboost --fs local --params-from catboost_local_nbr || exit 1
echo "RESULT: C5 CAT OK"
