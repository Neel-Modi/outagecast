#!/bin/bash
#SBATCH --job-name=v2_c6_abl
#SBATCH --account=YOUR_ACCOUNT-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
#SBATCH --gpus-per-node=1
# v2 C6.1: ablations of the tuned HG-STGN, 3 seeds each (abl_full and abl_plus_b reuse hgstgn and hgstgn_b).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
for v in abl_no_graph abl_no_gate abl_no_temporal abl_no_fcst abl_no_aux abl_gat; do python run_graph.py fit --variant ${v} --seeds 0,1,2 || exit 1; done
echo "RESULT: C6 ABL OK"
