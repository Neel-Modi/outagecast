#!/bin/bash
#SBATCH --job-name=v2_c1_bench
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C1.6: polars vs DuckDB on one full EAGLE-I year (2024, the largest file but one), steps 1-5.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/pipeline
python c1_labels.py bench --year 2024 || exit 1
echo "RESULT: C1 BENCH OK"
