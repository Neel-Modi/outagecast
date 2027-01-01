#!/bin/bash
#SBATCH --job-name=v2_c8_final
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:35:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C8/C9: compute totals, metrics.json, all tests, independent recompute, Checkpoint A file check.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/experiments
python compute_usage.py || exit 1
python make_metrics.py --compute $V2/results/compute.json || exit 1
python verify_c9.py || exit 1
cd $V2/code
mkdir -p $V2/results/verify
V2_DATA=1 python -m pytest v2/tests -q -rs 2>&1 | tee $V2/results/verify/pytest_all.txt
find /scratch/YOUR_ACCOUNT/$USER -newer $V2/checkpoints/DELTA_CHECKPOINT_A.txt -not -path '*/v2/*' 2>/dev/null | head -100 > $V2/results/verify/files_changed_outside_v2.txt
wc -l $V2/results/verify/files_changed_outside_v2.txt
echo "RESULT: C8 FINAL DONE"
