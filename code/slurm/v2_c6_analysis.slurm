#!/bin/bash
#SBATCH --job-name=v2_c6_analysis
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C6.5-6.6 and C8.1: error analysis, gate weights, SHAP, robustness summary, metrics.json.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
for w in errors gate shap robustness; do python run_c6.py $w || exit 1; done
python make_metrics.py || exit 1
echo "RESULT: C6 ANALYSIS OK"
