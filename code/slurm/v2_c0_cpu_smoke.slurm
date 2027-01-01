#!/bin/bash
#SBATCH --job-name=v2_c0_cpu
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C0.5c: CPU smoke test and pytest, then export the pinned env.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
python $V2/code/tools/env_smoke_test_v2.py || exit 1
cd $V2/code && python -m pytest v2/tests -q || exit 1
conda env export -p "$V2/envs/ds340w-v2" --no-builds > $V2/results/c0/environment_v2.yml
pip freeze > $V2/results/c0/pip_freeze_v2.txt
echo "RESULT: CPU SMOKE OK"
