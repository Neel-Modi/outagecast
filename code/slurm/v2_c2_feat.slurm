#!/bin/bash
#SBATCH --job-name=v2_c2_feat
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C2.1-4: hazard_day features (needs C1 scope and C2 prep), outlook share choice, lift table and figure, leakage tests.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/pipeline
python c2_hazards.py features || exit 1
python c2_hazards.py stats || exit 1
cd $V2/code
V2_DATA=1 python -m pytest v2/tests/test_c2_hazards.py -q -rs 2>&1 | tee $V2/results/hazards/pytest_c2.txt
test ${PIPESTATUS[0]} -eq 0 || exit 1
echo "RESULT: C2 FEAT OK"
