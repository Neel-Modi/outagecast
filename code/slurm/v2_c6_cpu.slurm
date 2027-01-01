#!/bin/bash
#SBATCH --job-name=v2_c6_cpu
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=08:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C6.2-6.4 (LightGBM side): oracle inputs and oracle model, label sensitivity, rolling origin, region holdout, sensitivity runs.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
G="python run_gbm.py final --model lgbm --fs local+nbr --params-from lgbm_local_nbr"
python build_oracle.py || exit 1
$G --oracle --model-id lgbm_oracle || exit 1
for l in peak5 t1 t2; do $G --label $l || exit 1; done
for y in 2022 2023 2024 2025; do $G --train-years 2017-$((y-1)) --val-years $((y-1))-$((y-1)) --test-years $y-$y --fixed-iters-from lgbm__local_nbr --model-id roll${y}_lgbm || exit 1; done
for r in Northeast Midwest South West; do $G --exclude-region $r --model-id loro_${r}_lgbm || exit 1; done
$G --start-2015 --train-years 2015-2021 --model-id sens2015_lgbm || exit 1
$G --include-bad-mcc --model-id sensbad_lgbm || exit 1
echo "RESULT: C6 CPU OK"
