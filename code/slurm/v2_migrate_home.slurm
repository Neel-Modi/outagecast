#!/bin/bash
#SBATCH --job-name=v2_migrate
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:05:00
#SBATCH --output=/u/%u/v2h/logs/%x_%j.out
# v2 (D-027): after the NCSA /work/hdd outage of 2026-10-15/16, new files on some OSTs fail with "Disk quota
# exceeded" and some old files hang on read. Copy the v2 data folders the model chain needs to home
# (/u/$USER/v2h, a separate healthy file system), then replace each folder in v2/ by a symlink to its copy, so
# every /scratch/YOUR_ACCOUNT/$USER/v2/... path in the code keeps working. Nothing is deleted: old folders are renamed *_pre1016.
set -u
V2=/scratch/YOUR_ACCOUNT/$USER/v2
H=/u/$USER/v2h
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
ok=1
for d in features cubes processed results work models figs checkpoints; do
  [ -L "$V2/$d" ] && { echo "$d already a symlink"; continue; }
  [ -d "$V2/$d" ] || { mkdir -p "$H/$d"; ln -s "$H/$d" "$V2/$d"; echo "$d: new empty folder in home"; continue; }
  # per-folder limit: a file stuck on a recovering OST makes cp hang, so the folder is reported and skipped.
  # work/ holds C1 to C3 scratch files; the model chain only needs work/smoke (evalkit.py smoke paths).
  src="$V2/$d"; [ "$d" = work ] && src="$V2/work/smoke"
  mkdir -p "$H/$d.tmp"
  if timeout 1500 cp -a "$src" "$H/$d.tmp/"; then
    if [ "$d" = work ]; then :; else mv "$H/$d.tmp/$d" "$H/$d.tmp.x" && rmdir "$H/$d.tmp" && mv "$H/$d.tmp.x" "$H/$d.tmp"; fi
    a=$(find "$src" -type f | wc -l); b=$(find "$H/$d.tmp" -type f | wc -l)
    if [ "$a" = "$b" ]; then
      mv "$H/$d.tmp" "$H/$d" && mv "$V2/$d" "$V2/${d}_pre1016" && ln -s "$H/$d" "$V2/$d" && echo "$d: copied $b files, linked"
    else
      echo "$d: FILE COUNT MISMATCH $a vs $b, not linked"; ok=0
    fi
  else
    echo "$d: COPY FAILED OR TIMED OUT (rc $?), not linked"; ok=0
  fi
done
ls -la "$V2" | grep -- "->"
du -sh "$H"
[ $ok = 1 ] && echo "RESULT: MIGRATE OK" || { echo "RESULT: MIGRATE INCOMPLETE"; exit 1; }
