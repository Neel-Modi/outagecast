# DS 340W Team15 code (v2)

County-level U.S. power outage prediction.

## Layout
- `acquire/`, `quality/`, `target/`, `s03/`: v1 steps S03 to S06 (download, data quality audit, target analysis). Kept as is; their outputs are in `../results/`.
- `v2/`: post-meeting code.
  - `v2/models/`: HG-STGN reference implementation (`hgstgn.py`), graph ops without torch_geometric (`graph.py`), losses (`losses.py`), day-cube batching (`data.py`), training loop (`trainer.py`).
  - `v2/tests/`: unit tests (18). Run `python -m pytest v2/tests -q` from this folder.
  - `v2/demo_synthetic.py`: sanity demo on synthetic data (not a result for any report).
  - The Delta pipeline (`v2/pipeline/`, `v2/features/`, `v2/baselines/`, `v2/experiments/`, `v2/reports/`) was built with Claude Code.
- `slurm/`: batch job files (account `YOUR_ACCOUNT-delta-cpu` or `YOUR_ACCOUNT-delta-gpu`).
- `tools/`: Delta bridge (`delta_bridge.sh`, `dsend.sh`), `push_code.sh` (v2: pushes to `/scratch/YOUR_ACCOUNT/$USER/v2/code`), `drun.sh` (v2 env).
- `environment.yml`: pinned v1 env. `environment_v2_spec.yml`: what the v2 env needs (built and pinned on Delta in stage C0).

No data in git. Raw data lives on Delta under `/scratch/YOUR_ACCOUNT/$USER/raw` (read-only); v2 outputs under `/scratch/YOUR_ACCOUNT/$USER/v2`.
