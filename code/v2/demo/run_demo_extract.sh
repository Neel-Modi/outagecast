#!/bin/bash
# Run on Delta from the login node:  bash /scratch/YOUR_ACCOUNT/$USER/v2/demo/run_demo_extract.sh
# Takes a short cpu-interactive allocation, activates the v2 env, builds demo_extract.npz.
# Output goes to $DEMO_OUT (default ~/v2_demo, home file system) because the /work/hdd/YOUR_ACCOUNT
# group quota was over its hard limit on 2026-11-30. The script itself stays in v2/demo.
set -e
export DEMO_OUT=${DEMO_OUT:-$HOME/v2_demo}
mkdir -p "$DEMO_OUT"
cd "$DEMO_OUT"
srun --account=YOUR_ACCOUNT-delta-cpu --partition=cpu-interactive --nodes=1 --ntasks=1 --cpus-per-task=16 \
     --mem=96G --time=00:50:00 --job-name=v2_demo_extract --export=ALL \
     bash -c 'source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh && v2_activate && python /scratch/YOUR_ACCOUNT/$USER/v2/demo/make_demo_extract.py' \
  2>&1 | tee "$DEMO_OUT/make_demo_extract.log"
ls -la "$DEMO_OUT"
