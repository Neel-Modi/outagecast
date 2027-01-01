#!/bin/bash
#SBATCH --job-name=s06_target
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/logs/%x_%j.out
# usage: sbatch slurm/s06_target.slurm [d1|other|tests|all]
R=/scratch/YOUR_ACCOUNT/$USER
export XDG_CACHE_HOME=$R/.cache XDG_CONFIG_HOME=$R/.config MPLCONFIGDIR=$R/.config/matplotlib
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $R/envs/ds340w
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u) commit $(cat $R/code/COMMIT)"
cd $R/code
time python target/target_analysis.py --raw $R/raw --work $R/work --out $R/results/target
