#!/bin/bash
# S00: where should the conda env live? Times the full smoke-test import from
# (1) the env on /scratch (= /work/hdd), (2) a copy on node-local /tmp,
# (3) a copy on /work/nvme. Each import is run twice (cold, then warm).
#SBATCH --job-name=s00_envbench
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/logs/%x_%j.out

SRC=/scratch/YOUR_ACCOUNT/$USER/envs/ds340w
TEST=/scratch/YOUR_ACCOUNT/$USER/code/tools/env_smoke_test.py
NVME=/work/nvme/YOUR_ACCOUNT/$USER/envs/ds340w_bench
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
du -sh "$SRC"

t() { local s=$(date +%s.%N); "$@" > /dev/null 2>&1; local rc=$?; echo "$(echo "$(date +%s.%N) - $s" | bc) s rc=$rc"; }

echo "== scratch run1: $(t $SRC/bin/python $TEST)"
echo "== scratch run2: $(t $SRC/bin/python $TEST)"

echo "== copy to /tmp: $(t cp -a $SRC /tmp/ds340w)"
echo "== tmp run1: $(t /tmp/ds340w/bin/python $TEST)"
echo "== tmp run2: $(t /tmp/ds340w/bin/python $TEST)"
/tmp/ds340w/bin/python $TEST | tail -1

mkdir -p "$(dirname $NVME)"
echo "== copy to nvme: $(t cp -a $SRC $NVME)"
echo "== nvme run1: $(t $NVME/bin/python $TEST)"
echo "== nvme run2: $(t $NVME/bin/python $TEST)"
$NVME/bin/python $TEST | tail -1
echo "done at $(date)"
