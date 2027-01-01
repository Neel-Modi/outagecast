#!/bin/bash
#SBATCH --job-name=v2_c5_graph
#SBATCH --account=YOUR_ACCOUNT-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
#SBATCH --gpus-per-node=1
# v2 C5.4-5.6: HG-STGN, HG-STGN+B, GRU, GraphSAGE, GAT (3 seeds each, tuned HG-STGN settings).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
for v in hgstgn hgstgn_b gru sage gat; do python run_graph.py fit --variant $v --seeds 0,1,2 || exit 1; done
echo "RESULT: C5 GRAPH OK"
