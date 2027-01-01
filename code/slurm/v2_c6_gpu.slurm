#!/bin/bash
#SBATCH --job-name=v2_c6_gpu
#SBATCH --account=YOUR_ACCOUNT-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
#SBATCH --gpus-per-node=1
# v2 C6.2-6.4 (HG-STGN side, 1 seed each): oracle, label sensitivity, rolling origin, region holdout, sensitivity runs.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
H="python run_graph.py fit --variant hgstgn --seeds 0"
$H --oracle --model-id hgstgn_oracle || exit 1
for l in peak5 t1 t2; do $H --label $l || exit 1; done
for y in 2022 2023 2024 2025; do $H --train-years 2017-$((y-1)) --val-years $((y-1))-$((y-1)) --test-years $y-$y --epochs-from hgstgn --model-id roll${y}_hgstgn || exit 1; done
for r in Northeast Midwest South West; do $H --exclude-region $r --model-id loro_${r}_hgstgn || exit 1; done
$H --start-2015 --train-years 2015-2021 --model-id sens2015_hgstgn || exit 1
$H --include-bad-mcc --model-id sensbad_hgstgn || exit 1
echo "RESULT: C6 GPU OK"
