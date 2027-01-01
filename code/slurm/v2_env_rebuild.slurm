#!/bin/bash
#SBATCH --job-name=v2_env_rebuild
#SBATCH --account=YOUR_ACCOUNT-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:35:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2: rebuild the pinned env in a new prefix (ds340w-v2b) after the NCSA /work/hdd outage of 2026-10-15/16 left
# files of ds340w-v2 (incl. bin/python3.11) unreadable (D-027). Same versions as code/environment_v2.yml.
set -e
V2=/scratch/YOUR_ACCOUNT/$USER/v2
B=$V2/tmp/env_rebuild
export XDG_CACHE_HOME=$B/cache XDG_CONFIG_HOME=$B/config MPLCONFIGDIR=$B/mpl CONDA_PKGS_DIRS=$B/conda_pkgs PIP_CACHE_DIR=$B/pip TMPDIR=$B/tmp
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$MPLCONFIGDIR" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
P=$V2/envs/ds340w-v2b
rm -rf "$P"
# conda part: environment_v2.yml without its pip block, name and prefix lines
sed -e '/^  - pip:/,$d' -e '/^name:/d' -e '/^prefix:/d' $B/environment_v2.yml > $B/env_conda.yml
time conda env create -p "$P" -f $B/env_conda.yml
conda activate "$P"
time pip install --no-input torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
time pip install --no-input tabm==0.0.3 rtdl-num-embeddings==0.0.12
python - <<'PY'
import importlib
for m in ["polars","pyarrow","duckdb","pandas","numpy","scipy","sklearn","lightgbm","xgboost","catboost","optuna","shap",
          "geopandas","pyogrio","shapely","yaml","matplotlib","pytest","torch","tabm"]:
    importlib.import_module(m)
import torch, xgboost, lightgbm, catboost
print("imports OK", torch.__version__, xgboost.__version__, lightgbm.__version__, catboost.__version__)
print((torch.randn(256, 256) @ torch.randn(256, 256)).sum().item() != 0)
PY
conda list -p "$P" --export > $B/env_v2b_list.txt
diff <(grep -v '^#' $B/env_v2b_list.txt | cut -d= -f1,2 | sort) <(sed -n '/^dependencies:/,/^  - pip:/p' $B/environment_v2.yml | grep '^  - ' | sed 's/^  - //' | cut -d= -f1,2 | sort) && echo "conda versions match environment_v2.yml" || echo "VERSION DIFFERENCES ABOVE"
echo "RESULT: ENV V2B OK"
