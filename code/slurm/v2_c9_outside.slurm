#!/bin/bash
#SBATCH --job-name=v2_c9_outside
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:05:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C9: files changed outside v2 since the C0 record (2026-10-10 22:00 CDT). The final job's check used the
# migrated checkpoint file as reference (mtime 2026-10-17) and did not prune v2, so it hung and printed nothing.
# envs and conda_pkgs hang for minutes after the /work/hdd outage (D-027), so each folder gets its own limit.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
cd /scratch/YOUR_ACCOUNT/$USER
OUT=$V2/results/verify/outside_v2_since_c0.txt
: > $OUT
for d in $(ls -1A | grep -vx v2); do
  timeout 1800 find "$d" -newermt "2026-10-10 22:00" >> $OUT 2>&1
  echo "# $d rc=$?" >> $OUT
done
cat $OUT
echo "RESULT: C9 OUTSIDE CHECK DONE"
