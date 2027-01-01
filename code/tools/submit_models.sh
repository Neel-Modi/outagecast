#!/bin/bash
# v2: submit the whole C4-C8 chain on Delta. Usage (on Delta): bash submit_models.sh <C3 job id> [smoke start step]
# The optional second argument skips smoke steps an earlier smoke run already passed (v2_c5_smoke.sh, SMOKE_FROM).
# The smoke job must pass before any full model job starts (afterok chain). Prints every job id.
set -e
cd /scratch/YOUR_ACCOUNT/$USER/v2/code/slurm
S() { sbatch --parsable "$@"; }
c3=$1
# C3 job id "none" submits the smoke job without a dependency (use when C3 already passed and Slurm no longer knows the id).
if [ "$c3" = none ]; then smoke=$(S --export=ALL,SMOKE_FROM=${2:-1} v2_c5_smoke.slurm); else smoke=$(S --dependency=afterok:$c3 --export=ALL,SMOKE_FROM=${2:-1} v2_c5_smoke.slurm); fi
eda=$(S --dependency=afterok:$smoke v2_c4_eda.slurm)
simple=$(S --dependency=afterok:$smoke v2_c5_simple.slurm)
sk=$(S --dependency=afterok:$smoke v2_c5_sk.slurm)
lnbr=$(S --dependency=afterok:$smoke v2_c5_lgbm_nbr.slurm)
lloc=$(S --dependency=afterok:$smoke v2_c5_lgbm_loc.slurm)
xgb=$(S --dependency=afterok:$smoke v2_c5_xgb.slurm)
cat=$(S --dependency=afterok:$smoke v2_c5_cat.slurm)
tnn=$(S --dependency=afterok:$smoke v2_c5_tabnn.slurm)
tune=$(S --dependency=afterok:$smoke v2_c5_hg_tune.slurm)
graph=$(S --dependency=afterok:$tune:$lnbr v2_c5_graph.slurm)
abl=$(S --dependency=afterok:$tune v2_c6_abl.slurm)
ens=$(S --dependency=afterok:$graph:$lnbr:$lloc:$simple:$sk:$tnn v2_c5_ens.slurm)
c6cpu=$(S --dependency=afterok:$lnbr v2_c6_cpu.slurm)
c6gpu=$(S --dependency=afterok:$graph:$c6cpu v2_c6_gpu.slurm)
ana=$(S --dependency=afterok:$ens:$abl:$c6cpu:$c6gpu:$xgb:$cat v2_c6_analysis.slurm)
fin=$(S --dependency=afterok:$ana:$eda v2_c8_final.slurm)
echo "JOBS smoke=$smoke eda=$eda simple=$simple sk=$sk lgbm_nbr=$lnbr lgbm_loc=$lloc xgb=$xgb cat=$cat tabnn=$tnn hg_tune=$tune graph=$graph abl=$abl ens=$ens c6cpu=$c6cpu c6gpu=$c6gpu analysis=$ana final=$fin"
