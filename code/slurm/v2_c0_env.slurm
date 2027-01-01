#!/bin/bash
#SBATCH --job-name=v2_c0_env
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C0.5a: build the conda part of the v2 env (pip part, torch and tabm, is added in the GPU job).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
set -e
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ -d "$V2/envs/ds340w-v2" ]; then echo "env exists, skipping create"; exit 0; fi
# conda section of code/environment_v2_spec.yml, without the pip block
time conda create -y -p "$V2/envs/ds340w-v2" -c conda-forge --override-channels \
  python=3.11 polars pyarrow duckdb pandas numpy scipy scikit-learn lightgbm xgboost catboost \
  optuna shap geopandas pyogrio shapely netcdf4 xarray pyyaml matplotlib pytest requests pip
conda list -p "$V2/envs/ds340w-v2" | head -5
echo "RESULT: ENV CREATED"
