#!/bin/bash
#SBATCH --job-name=v2_c5_lgbm_nbr
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=06:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C5.3/C5.6: LightGBM tune + final on local+nbr, then out-of-fold logits for HG-STGN+B.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
python run_gbm.py tune --model lgbm --fs local+nbr --trials 30 || exit 1
python run_gbm.py final --model lgbm --fs local+nbr || exit 1
python run_gbm.py oof --fs local+nbr || exit 1
echo "RESULT: C5 LGBM NBR OK"
