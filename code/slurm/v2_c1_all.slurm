#!/bin/bash
#SBATCH --job-name=v2_c1_all
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:35:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C1.1-5: every EAGLE-I year with the benchmark's engine, then the county-day table, labels and stats.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/pipeline
python c1_labels.py all --engine auto || exit 1
python c1_labels.py assemble || exit 1
du -sh $V2/processed/c1_parts $V2/processed/county_day.parquet
echo "RESULT: C1 ALL OK"
