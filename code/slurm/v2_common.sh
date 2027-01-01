# v2: sourced by every v2 Slurm job. Keeps every cache and temp file under $V2 (CLAUDE.md rule 7, D-015).
export V2=/scratch/YOUR_ACCOUNT/$USER/v2
export XDG_CACHE_HOME=$V2/tmp/cache XDG_CONFIG_HOME=$V2/tmp/config MPLCONFIGDIR=$V2/tmp/mpl
export CONDA_PKGS_DIRS=$V2/tmp/conda_pkgs PIP_CACHE_DIR=$V2/tmp/pip TMPDIR=$V2/tmp/job_${SLURM_JOB_ID:-x}
export CONDA_ENVS_PATH=$V2/envs
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$MPLCONFIGDIR" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR"
v2_activate() {
  module load miniforge3-python
  source "$(conda info --base)/etc/profile.d/conda.sh"
  # ds340w-v2b = rebuild after the /work/hdd outage (D-027); same pinned versions
  if [ -x "$V2/envs/ds340w-v2b/bin/python" ]; then conda activate "$V2/envs/ds340w-v2b"; else conda activate "$V2/envs/ds340w-v2"; fi
}
echo "job ${SLURM_JOB_ID:-none} ($SLURM_JOB_NAME) on $(hostname) at $(date -Is)"
