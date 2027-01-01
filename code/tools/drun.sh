#!/usr/bin/env bash
# v2. Usage: drun.sh local_script.py [timeout] [args...]
# Runs a small script on the Delta LOGIN node with the v2 env (cwd = /scratch/YOUR_ACCOUNT/$USER/v2).
# Only for quick checks. Anything heavy goes in an sbatch job.
f=$1; t=${2:-300}; shift 2 2>/dev/null
b=$(base64 -w0 "$f")
"$(dirname "$0")/dsend.sh" "cd /scratch/YOUR_ACCOUNT/\$USER/v2 && mkdir -p work/tmp && echo $b | base64 -d > work/tmp/$(basename "$f") && envs/ds340w-v2/bin/python work/tmp/$(basename "$f") $*" "$t"
