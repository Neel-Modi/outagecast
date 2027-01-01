#!/bin/bash
#SBATCH --job-name=v2_c2_prep
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:35:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C2.1-2: zone polygons -> counties, warning rows -> county rows, Day 2 outlook polygons -> county categories.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
cd $V2/code/v2/pipeline
python c2_hazards.py zones || exit 1
python c2_hazards.py products || exit 1
python c2_hazards.py outlooks || exit 1
echo "RESULT: C2 PREP OK"
