#!/bin/bash
#SBATCH --job-name=v2_c0_gpu
#SBATCH --account=YOUR_ACCOUNT-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/YOUR_ACCOUNT/%u/v2/logs/%x_%j.out
# v2 C0.5b: install PyTorch built for the driver seen by nvidia-smi, then tabm, then GPU smoke test and pytest.
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
nvidia-smi
drv=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')
echo "driver supports CUDA $drv"
if ! python -c "import torch" 2>/dev/null; then
  # newest wheel index that the driver supports
  for cu in 130 129 128 126 124 121 118; do
    need="${cu:0:2}.${cu:2}"
    if awk -v d="$drv" -v n="$need" 'BEGIN{exit !(d+0 >= n+0)}'; then
      echo "trying torch index cu$cu"
      pip install torch --index-url https://download.pytorch.org/whl/cu$cu && break
    fi
  done
fi
python -c "import tabm" 2>/dev/null || pip install tabm
python $V2/code/tools/env_smoke_test_v2.py --cuda || exit 1
cd $V2/code && python -m pytest v2/tests -q
