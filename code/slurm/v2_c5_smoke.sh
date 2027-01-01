#!/bin/bash
# Smoke run of every C5/C6 runner on about 10% of counties (tabular) or 1 epoch (cubes). Outputs: v2/work/smoke.
# SMOKE_FROM=k skips steps 1..k-1 when an earlier smoke run already passed them (their outputs stay in v2/work/smoke).
source /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm/v2_common.sh
v2_activate
export V2_SMOKE=1
cd $V2/code/v2/experiments
n=0
step() { n=$((n+1)); if [ $n -lt ${SMOKE_FROM:-1} ]; then echo "skip step $n: $*"; return 0; fi; echo "+ step $n: $*"; "$@"; }
step python run_baselines.py simple || exit 1
step python run_baselines.py dtree || exit 1
step python run_gbm.py tune --model lgbm --fs local+nbr --trials 2 || exit 1
step python run_gbm.py final --model lgbm --fs local+nbr || exit 1
step python run_gbm.py oof --fs local+nbr || exit 1
step python run_gbm.py tune --model xgb --fs local+nbr --trials 1 || exit 1
step python run_gbm.py final --model xgb --fs local --params-from xgb_local_nbr || exit 1
step python run_gbm.py tune --model catboost --fs local+nbr --trials 1 || exit 1
step python run_gbm.py final --model catboost --fs local+nbr || exit 1
step python run_tabnn.py --model mlp || exit 1
step python run_tabnn.py --model tabm || exit 1
step python run_graph.py tune --trials 1 --epochs 1 || exit 1
step python run_graph.py fit --variant hgstgn --seeds 0,1 --epochs 1 || exit 1
step python run_graph.py fit --variant hgstgn_b --seeds 0 --epochs 1 || exit 1
step python run_graph.py fit --variant abl_gat --seeds 0 --epochs 1 || exit 1
step python run_graph.py fit --variant hgstgn --seeds 0 --train-years 2017-2022 --val-years 2022-2022 --test-years 2023-2023 --epochs-from hgstgn --model-id roll2023_hgstgn || exit 1
step python run_graph.py fit --variant hgstgn --seeds 0 --epochs 1 --exclude-region South --model-id loro_South_hgstgn || exit 1
step python run_gbm.py final --model lgbm --fs local+nbr --params-from lgbm_local_nbr --train-years 2017-2022 --val-years 2022-2022 --test-years 2023-2023 --fixed-iters-from lgbm__local_nbr --model-id roll2023_lgbm || exit 1
step python run_gbm.py final --model lgbm --fs local+nbr --params-from lgbm_local_nbr --exclude-region South --model-id loro_South_lgbm || exit 1
step python run_gbm.py final --model lgbm --fs local+nbr --params-from lgbm_local_nbr --label t1 || exit 1
step python run_ensemble.py ensemble || exit 1
step python run_ensemble.py figs || exit 1
for w in errors gate shap robustness; do python run_c6.py $w || exit 1; done
step python make_metrics.py || exit 1
echo "RESULT: SMOKE OK"
