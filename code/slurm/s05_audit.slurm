#!/bin/bash
#SBATCH --job-name=s05_audit
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/logs/%x_%j.out
# usage: sbatch slurm/s05_audit.slurm [d1|other|tests|all]
R=/scratch/YOUR_ACCOUNT/$USER
export XDG_CACHE_HOME=$R/.cache XDG_CONFIG_HOME=$R/.config MPLCONFIGDIR=$R/.config/matplotlib
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $R/envs/ds340w
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u) commit $(cat $R/code/COMMIT)"
cd $R/code
W="--raw $R/raw --work $R/work --out $R/results/quality"
what=${1:-all}
[[ $what == d1 || $what == all ]] && time python quality/audit_d1.py $W
[[ $what == other || $what == all ]] && time python quality/audit_other.py $W
[[ $what == tests || $what == all ]] && RAW=$R/raw WORK=$R/work OUT=$R/results/quality python -m pytest -q tests/ 2>&1 | tee $R/results/quality/pytest_output.txt
exit 0
