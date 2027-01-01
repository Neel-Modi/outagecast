#!/bin/bash
#SBATCH --job-name=v2_c5_xgb
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=06:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C5.3: XGBoost tuned on local+nbr, final on both feature sets. CPU build of xgboost (D-026).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
python run_gbm.py tune --model xgb --fs local+nbr --trials 25 || exit 1
python run_gbm.py final --model xgb --fs local+nbr || exit 1
python run_gbm.py final --model xgb --fs local --params-from xgb_local_nbr || exit 1
echo "RESULT: C5 XGB OK"
