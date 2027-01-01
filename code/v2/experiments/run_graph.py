"""C5.4-5.6 and C6.1: sequence and graph models on the day cubes (all share the HG-STGN code base).

usage: python run_graph.py tune  --trials 30                 Optuna search for HG-STGN on validation AP
       python run_graph.py fit   --variant hgstgn --seeds 0,1,2 [--label main] [--model-id ...]
variants: gru (use_graph=False, use_gate=False), sage (use_temporal=False, use_gate=False), gat (sage + gnn_type=gat),
          hgstgn (tuned), hgstgn_b (tuned + LightGBM out-of-fold logit), ablations abl_full, abl_no_graph,
          abl_no_gate, abl_no_temporal, abl_no_fcst, abl_no_aux, abl_gat, abl_plus_b.
GRU, SAGE and GAT take the tuned HG-STGN width, learning rate and loss, so the comparison isolates the parts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import evalkit as ek  # noqa: E402
from v2.models.data import DayBatcher, DayCubes  # noqa: E402
from v2.models.hgstgn import HGSTGN, HGSTGNConfig, count_parameters  # noqa: E402
from v2.models.trainer import fit, predict  # noqa: E402

C = ek.P["cubes"]
OUT = os.path.join(ek.P["models"], "graph")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT = {"d_model": 64, "n_experts": 4, "n_gnn_layers": 2, "gnn_type": "sage", "hist_len": 14, "gate_noise": 0.0,
           "dropout": 0.1, "lr": 1e-3, "loss": {"kind": "focal", "gamma": 2.0, "alpha": 0.25, "lambda_mag": 0.1,
                                                "lambda_bal": 0.01}}
VARIANTS = {
    "gru": dict(use_graph=False, use_gate=False), "sage": dict(use_temporal=False, use_gate=False),
    "gat": dict(use_temporal=False, use_gate=False, gnn_type="gat"), "hgstgn": {}, "hgstgn_b": dict(use_baseline_logit=True),
    "abl_full": {}, "abl_no_graph": dict(use_graph=False), "abl_no_gate": dict(use_gate=False),
    "abl_no_temporal": dict(use_temporal=False), "abl_no_fcst": dict(use_fcst=False),
    "abl_no_aux": dict(use_aux_magnitude=False), "abl_gat": dict(gnn_type="gat"), "abl_plus_b": dict(use_baseline_logit=True),
}


REGION = {"Northeast": ['23', '25', '33', '44', '50', '34', '36', '42'],
          "Midwest": ['17', '18', '26', '39', '55', '19', '20', '27', '29', '31', '38', '46'],
          "South": ['10', '11', '12', '13', '24', '37', '45', '51', '54', '01', '21', '28', '47', '05', '22', '40', '48']}


def region_of(fips: str) -> str:
    return next((r for r, sts in REGION.items() if fips[:2] in sts), "West")


def load_cubes(label: str = "main", base: bool = False, oracle: bool = False, mask_name: str = "mask") -> tuple[DayCubes, dict, torch.Tensor]:
    meta = json.load(open(os.path.join(C, "meta.json")))
    ld = lambda n: np.load(os.path.join(C, f"{n}.npy"))
    bl = None
    if base:
        o = pd.read_parquet(os.path.join(ek.P["models"], "gbm", "lgbm_oof_logits.parquet"))
        nidx = {f: i for i, f in enumerate(meta["nodes"])}
        didx = {d: i for i, d in enumerate(meta["days"])}
        bl = np.zeros(ld("mask").shape, np.float32)
        bl[o.fips.map(nidx).values, pd.to_datetime(o.day).dt.strftime("%Y-%m-%d").map(didx).values] = o.logit.values
    fcst = ld("fcst")
    if oracle:      # same-day observed information (upper bound only, C6.2)
        fcst = np.concatenate([fcst, ld("fcst_oracle")], axis=2)
    if mask_name == "mask_2015":     # 2015-start sensitivity: every in-scope row except bad-MCC counties
        m = ld("mask")
        mk = ld("mask_all") & m.any(axis=1)[:, None]
    else:
        mk = ld(mask_name)
    cubes = DayCubes(hist=ld("hist"), fcst=fcst, static=ld("static"), cal=ld("cal"), y=ld(f"y_{label}"),
                     ymag=ld("ymag"), mask=mk, base_logit=bl)
    ei = torch.as_tensor(ld("edge_index"), dtype=torch.long)
    return cubes, meta, ei


RANGES: dict = {}          # optional overrides, e.g. {"train": (2017, 2023), "test": (2024, 2024)}


def split_days(meta, split):
    days = np.array(meta["days"])
    if split in RANGES:
        y0, y1 = RANGES[split]
        a, b = f"{y0}-01-01", f"{y1}-12-31"
    else:
        a, b = meta["split_days"][split]
    return np.nonzero((days >= a) & (days <= b))[0]


def build(cubes, hp: dict, overrides: dict) -> HGSTGN:
    cfg = HGSTGNConfig(n_hist_feat=cubes.hist.shape[2], n_fcst_feat=cubes.fcst.shape[2], n_static_feat=cubes.static.shape[1],
                       n_cal_feat=cubes.cal.shape[1], hist_len=hp["hist_len"], d_model=hp["d_model"],
                       n_gnn_layers=hp["n_gnn_layers"], gnn_type=hp["gnn_type"], n_experts=hp["n_experts"],
                       gate_noise=hp["gate_noise"], dropout=hp["dropout"])
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return HGSTGN(cfg)


def rows(meta, day_idx, prob, y, mask) -> pd.DataFrame:
    """Flatten [D, N] predictions to (fips, day, y, score) rows where mask is set."""
    days = np.array(meta["days"])[day_idx]
    nodes = np.array(meta["nodes"])
    d, n = np.nonzero(mask.astype(bool))
    return pd.DataFrame({"fips": nodes[n], "day": pd.to_datetime(days[d]).astype("datetime64[ns]"), "y": y[d, n].astype("int8"),
                         "score": prob[d, n]}).sort_values(["fips", "day"]).reset_index(drop=True)


def train_one(cubes, meta, ei, hp, overrides, seed, epochs, patience, log=print, train_cubes=None, keep_last=False):
    """train_cubes: optional copy of cubes with a reduced mask (region holdout), used for training and early stopping."""
    model = build(cubes, hp, overrides)
    tr = DayBatcher(train_cubes or cubes, split_days(meta, "train"), hp["hist_len"], device=DEV)
    va = DayBatcher(train_cubes or cubes, split_days(meta, "val"), hp["hist_len"], device=DEV)   # held-out region never used
    res = fit(model, tr, va, ei, hp["loss"], {"lr": hp["lr"], "weight_decay": 1e-4, "epochs": epochs, "batch_days": 8,
                                              "patience": patience, "grad_clip": 1.0, "amp": True, "keep_last": keep_last},
              log=log, seed=seed, device=DEV)
    return model, res


def tune(a):
    import optuna
    cubes, meta, ei = load_cubes()
    trials = []

    def obj(trial):
        loss_kind = trial.suggest_categorical("loss", ["focal", "wbce"])
        hp = {"d_model": trial.suggest_categorical("d_model", [64, 128]),
              "n_experts": trial.suggest_categorical("n_experts", [3, 4, 6]),
              "n_gnn_layers": trial.suggest_categorical("n_gnn_layers", [1, 2, 3]),
              "gnn_type": trial.suggest_categorical("gnn_type", ["sage", "gat"]),
              "hist_len": trial.suggest_categorical("hist_len", [7, 14]),
              "gate_noise": trial.suggest_categorical("gate_noise", [0.0, 1.0]),
              "dropout": trial.suggest_float("dropout", 0.0, 0.3),
              "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True)}
        loss = {"kind": loss_kind, "lambda_mag": trial.suggest_categorical("lambda_mag", [0.0, 0.1, 0.3]),
                "lambda_bal": trial.suggest_categorical("lambda_bal", [0.01, 0.1])}
        if loss_kind == "focal":
            loss.update(gamma=trial.suggest_categorical("gamma", [1.0, 2.0]), alpha=trial.suggest_categorical("alpha", [0.25, 0.5]))
        else:
            loss.update(pos_weight=trial.suggest_categorical("pos_weight", [5.0, 20.0]))
        hp["loss"] = loss
        t0 = time.time()
        _, res = train_one(cubes, meta, ei, hp, {}, seed=0, epochs=a.epochs, patience=3, log=lambda r: None)
        trials.append({"trial": trial.number, **{k: v for k, v in hp.items() if k != "loss"}, **loss,
                       "val_ap": res["best_val_pr_auc"], "epochs_run": len(res["history"]), "sec": round(time.time() - t0)})
        print(json.dumps(trials[-1]), flush=True)
        return res["best_val_pr_auc"]

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=340))
    st.optimize(obj, n_trials=a.trials)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(trials).to_csv(os.path.join(OUT, "tune_hgstgn.csv"), index=False)
    b = st.best_params
    hp = {k: b[k] for k in ("d_model", "n_experts", "n_gnn_layers", "gnn_type", "hist_len", "gate_noise", "dropout", "lr")}
    hp["loss"] = {k: b[k] for k in ("lambda_mag", "lambda_bal", "gamma", "alpha", "pos_weight") if k in b}
    hp["loss"]["kind"] = b["loss"]
    json.dump({"hp": hp, "best_val_ap": st.best_value, "trials": a.trials, "job": os.environ.get("SLURM_JOB_ID")},
              open(os.path.join(OUT, "best_hgstgn.json"), "w"), indent=1)
    print("BEST", st.best_value, json.dumps(hp), flush=True)


def hp_for(variant: str) -> dict:
    p = os.path.join(OUT, "best_hgstgn.json")
    hp = json.load(open(p))["hp"] if os.path.exists(p) else dict(DEFAULT)
    if variant in ("gru", "sage", "gat"):
        hp = dict(hp, n_experts=1)
        if variant != "gat":
            hp["gnn_type"] = "sage"
        if variant == "gru":
            hp["n_gnn_layers"] = 0
    return hp


def fit_variant(a):
    variant = a.variant
    over = dict(VARIANTS[variant])
    hp = hp_for(variant)
    if "gnn_type" in over:
        g = over.pop("gnn_type")
        # the GAT ablation swaps the layer type relative to the tuned model (GAT if tuned SAGE, SAGE if tuned GAT)
        hp["gnn_type"] = ("sage" if hp["gnn_type"] == "gat" else "gat") if variant == "abl_gat" else g
    if a.epochs_from:          # fixed training length from a main-model card (rolling origin has no clean val period)
        c = json.load(open(os.path.join(ek.CARDS, f"{a.epochs_from}.json")))
        a.epochs = int(np.median([r["best_epoch"] + 1 for r in c["params"]["seed_runs"]]))
        a.keep_last = True
    for k in ("train", "val", "test"):
        r = getattr(a, f"{k}_years")
        if r:
            RANGES[k] = tuple(int(x) for x in r.split("-"))
    cubes, meta, ei = load_cubes(label=a.label, base=bool(over.get("use_baseline_logit")), oracle=a.oracle,
                                 mask_name="mask_all" if a.include_bad_mcc else ("mask_2015" if a.start_2015 else "mask"))
    train_cubes, eval_mask = None, cubes.mask
    if a.exclude_region:        # leave-one-region-out: no loss on the region's counties, scored only on them
        inreg = np.array([region_of(f) == a.exclude_region for f in meta["nodes"]])
        import dataclasses
        train_cubes = dataclasses.replace(cubes, mask=cubes.mask & ~inreg[:, None])
        eval_mask = cubes.mask & inreg[:, None]
    seeds = [int(s) for s in a.seeds.split(",")]
    vd, td = split_days(meta, "val"), split_days(meta, "test")
    vals, tests, seed_rows = [], [], []
    t0 = time.time()
    for s in seeds:
        model, res = train_one(cubes, meta, ei, hp, over, seed=s, epochs=a.epochs, patience=a.patience,
                               train_cubes=train_cubes, keep_last=a.keep_last)
        pv, yv, mv, _ = predict(model, DayBatcher(cubes, vd, hp["hist_len"], device=DEV), ei.to(DEV))
        pt, yt, mt, gt = predict(model, DayBatcher(cubes, td, hp["hist_len"], device=DEV), ei.to(DEV))
        mt = eval_mask[:, td].T if a.exclude_region else mt
        mv = train_cubes.mask[:, vd].T if a.exclude_region else mv
        vals.append(rows(meta, vd, pv, yv, mv))
        tests.append(rows(meta, td, pt, yt, mt))
        best_ep = int(np.nanargmax([h["val_pr_auc"] for h in res["history"]]))
        seed_rows.append({"seed": s, "val_ap": res["best_val_pr_auc"], "epochs": len(res["history"]), "best_epoch": best_ep,
                          "sec": res["seconds"]})
        mid = a.model_id or (variant if a.label == "main" else f"{variant}_{a.label}")
        os.makedirs(OUT, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(OUT, f"{mid}_seed{s}.pt"))
        if s == seeds[0] and model.cfg.use_gate:
            np.save(os.path.join(OUT, f"{mid}_test_gates.npy"), gt.astype(np.float16))
    mid = a.model_id or (variant if a.label == "main" else f"{variant}_{a.label}")
    card = ek.finish_multi(mid, vals, tests, params={**{k: v for k, v in hp.items()}, "overrides": over, "seeds": seeds,
                           "label": a.label, "n_params": count_parameters(model), "config": model.cfg.to_dict(),
                           "seed_runs": seed_rows}, fit_minutes=(time.time() - t0) / 60)
    return card


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tune", "fit"])
    ap.add_argument("--variant", default="hgstgn", choices=list(VARIANTS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--label", default="main")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--train-years", default=None, help="e.g. 2017-2023 (rolling origin, 2015 start)")
    ap.add_argument("--val-years", default=None)
    ap.add_argument("--test-years", default=None)
    ap.add_argument("--keep-last", action="store_true", help="train exactly --epochs, keep the last state")
    ap.add_argument("--exclude-region", default=None, choices=[None, "Northeast", "Midwest", "South", "West"])
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--epochs-from", default=None, help="model card whose median best epoch sets --epochs (keep last)")
    ap.add_argument("--include-bad-mcc", action="store_true")
    ap.add_argument("--start-2015", action="store_true", help="use 2015-2016 rows too (pass --train-years 2015-2021)")
    a = ap.parse_args()
    if a.what == "tune":
        a.epochs = min(a.epochs, 15)
        tune(a)
    else:
        fit_variant(a)
