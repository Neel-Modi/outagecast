#!/bin/bash
#SBATCH --job-name=s04_download
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/logs/%x_%j.out
# usage: sbatch slurm/s04_download.slurm [extra download.py args, e.g. --rehash]
R=/scratch/YOUR_ACCOUNT/$USER
export XDG_CACHE_HOME=$R/.cache XDG_CONFIG_HOME=$R/.config MPLCONFIGDIR=$R/.config/matplotlib
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $R/envs/ds340w
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u) commit $(cat $R/code/COMMIT 2>/dev/null)"
cd $R/code
time python acquire/download.py --config acquire/sources.yaml --raw $R/raw "$@"
