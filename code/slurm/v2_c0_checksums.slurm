#!/bin/bash
#SBATCH --job-name=v2_c0_sha
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C0.4: re-verify the read-only raw store against raw/MANIFEST.csv (no writes outside v2).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
mkdir -p $V2/results/c0
time python3 $V2/code/tools/verify_raw_manifest.py /scratch/YOUR_ACCOUNT/$USER/raw/MANIFEST.csv \
  $V2/results/c0/raw_checksums.csv 8
