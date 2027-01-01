#!/bin/bash
#SBATCH --job-name=v2_c1_tests
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C1.7: Harris County case files, then every test (unit + real-data hand calculations, reconciliation, determinism).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/pipeline
python c1_case_harris.py || exit 1
cd $V2/code
V2_DATA=1 python -m pytest v2/tests -q -rs 2>&1 | tee $V2/results/labels/pytest_c1.txt
test ${PIPESTATUS[0]} -eq 0 || exit 1
echo "RESULT: C1 TESTS OK"
