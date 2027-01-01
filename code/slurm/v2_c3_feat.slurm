#!/bin/bash
#SBATCH --job-name=v2_c3_feat
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=03:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C3: history blocks, static features, county graph, tabular tables, day cubes, then the C3 leakage tests.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/pipeline
python c3_history.py || exit 1
python c3_static.py static || exit 1
python c3_static.py graph || exit 1
python c3_build.py tabular || exit 1
python c3_build.py cubes || exit 1
du -sh $V2/features $V2/cubes
mkdir -p $V2/results/features
cd $V2/code
V2_DATA=1 python -m pytest v2/tests/test_c3_features.py -q -rs 2>&1 | tee $V2/results/features/pytest_c3.txt
test ${PIPESTATUS[0]} -eq 0 || exit 1
echo "RESULT: C3 FEAT OK"
