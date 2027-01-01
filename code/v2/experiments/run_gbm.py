"""C5.3 and C5.6: gradient-boosted trees (LightGBM, XGBoost, CatBoost) with Optuna, and the LightGBM out-of-fold
logits for the stacked HG-STGN+B.

usage: python run_gbm.py tune  --model lgbm|xgb|catboost --fs local|local+nbr --trials 30
       python run_gbm.py final --model lgbm --fs local+nbr          (best params, full training years, val+test)
       python run_gbm.py oof   --fs local+nbr                       (LightGBM leave-one-year-out logits, D-024)

Tuning (D-024): Optuna TPE with a fixed trial budget per model. Each trial trains on all training positives plus a
fixed 25% sample of training negatives (seeded) and early-stops on validation average precision. The best
configuration is then refit on every training row with early stopping on validation AP, and only that refit is
scored on the test years. Subsampling negatives changes the base rate the trees see, not the order they learn,
and the final refit uses the full data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402

SEED = 340
OUT = os.path.join(ek.P["models"], "gbm")
NEG_FRAC = 0.25


def data(fs_name: str, label: str = "main"):
    cols = ek.feature_sets()[fs_name]
    tr, val, test = (ek.load_split(s, label=label, columns=cols) for s in ("train", "val", "test"))
    return cols, tr, val, test


def subsample(tr: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    keep = (tr.y.values == 1) | (rng.random(len(tr)) < NEG_FRAC)
    return tr[keep]


def fit_lgbm(params, Xtr, ytr, Xv, yv, threads):
    import lightgbm as lgb
    p = {"objective": "binary", "metric": "average_precision", "verbosity": -1, "num_threads": threads, "seed": SEED,
         "bagging_freq": 1, "max_bin": 255, **params}
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    dv = lgb.Dataset(Xv, yv, reference=dtr)
    m = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    return m, m.best_iteration


def fit_xgb(params, Xtr, ytr, Xv, yv, threads):
    import xgboost as xgb
    # The pinned xgboost is the conda-forge CPU build (env solved on a login node, no __cuda), so it runs on the
    # CPU partition (D-026). XGB_DEVICE=cuda only helps with a CUDA build.
    p = {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist",
         "device": os.environ.get("XGB_DEVICE", "cpu"), "nthread": threads, "seed": SEED, "max_bin": 256, **params}
    dtr = xgb.QuantileDMatrix(Xtr, ytr)
    dv = xgb.QuantileDMatrix(Xv, yv, ref=dtr)
    m = xgb.train(p, dtr, num_boost_round=3000, evals=[(dv, "val")], early_stopping_rounds=100, verbose_eval=False)
    return m, m.best_iteration + 1


def fit_cat(params, Xtr, ytr, Xv, yv, threads):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=3000, task_type="GPU", devices="0", random_seed=SEED, eval_metric="PRAUC",
                           metric_period=25, od_type="Iter", od_wait=100, use_best_model=True, verbose=False,
                           border_count=254, **params)
    m.fit(Xtr, ytr, eval_set=(Xv, yv))
    return m, m.get_best_iteration() + 1


def predict(model_name, m, X):
    if model_name == "lgbm":
        return m.predict(X, num_iteration=m.best_iteration)
    if model_name == "xgb":
        import xgboost as xgb
        return m.predict(xgb.DMatrix(X), iteration_range=(0, m.best_iteration + 1))
    return m.predict_proba(X)[:, 1]


FIT = {"lgbm": fit_lgbm, "xgb": fit_xgb, "catboost": fit_cat}


def space(trial, model):
    if model == "lgbm":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 31, 511, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 50, 3000, log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
                "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100, log=True)}
    if model == "xgb":
        return {"eta": trial.suggest_float("eta", 0.02, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 300, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "lambda": trial.suggest_float("lambda", 1e-3, 100, log=True)}
    return {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 100, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-2, 10, log=True)}


def tune(a):
    import optuna
    from sklearn.metrics import average_precision_score as aps
    cols, tr, val, test = data(a.fs)
    sub = subsample(tr)
    Xs, ys = sub[cols].to_numpy(np.float32), sub.y.values
    Xv, yv = val[cols].to_numpy(np.float32), val.y.values
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    log = []

    def obj(trial):
        t0 = time.time()
        params = space(trial, a.model)
        m, it = FIT[a.model](params, Xs, ys, Xv, yv, threads)
        ap = aps(yv, predict(a.model, m, Xv))
        log.append({"trial": trial.number, **params, "iters": it, "val_ap": ap, "sec": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        return ap

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=a.trials)
    os.makedirs(OUT, exist_ok=True)
    tag = f"{a.model}_{a.fs.replace('+', '_')}"
    pd.DataFrame(log).to_csv(os.path.join(OUT, f"tune_{tag}.csv"), index=False)
    json.dump({"best_params": st.best_params, "best_val_ap_subsampled": st.best_value, "trials": a.trials,
               "neg_frac": NEG_FRAC, "job": os.environ.get("SLURM_JOB_ID")},
              open(os.path.join(OUT, f"best_{tag}.json"), "w"), indent=1)
    print("BEST", tag, st.best_value, st.best_params, flush=True)


REGION = {"Northeast": ['23', '25', '33', '44', '50', '34', '36', '42'],
          "Midwest": ['17', '18', '26', '39', '55', '19', '20', '27', '29', '31', '38', '46'],
          "South": ['10', '11', '12', '13', '24', '37', '45', '51', '54', '01', '21', '28', '47', '05', '22', '40', '48']}


def region_of(fips: pd.Series) -> pd.Series:
    out = pd.Series("West", index=fips.index)
    for r, sts in REGION.items():
        out[fips.str[:2].isin(sts)] = r
    return out


def custom_data(a, cols):
    """C6 variants: custom year ranges, bad-MCC rows included, oracle columns appended."""
    rng = lambda r: tuple(int(x) for x in r.split("-"))
    incl = a.include_bad_mcc
    extra = []
    if a.oracle:
        extra = json.load(open(os.path.join(ek.P["features"], "oracle_cols.json")))
    def get(split, years):
        if years:
            d = ek.load_split("all", label=a.label, columns=cols, include_bad_mcc=incl, years=rng(years))
        else:
            d = ek.load_split(split, label=a.label, columns=cols, include_bad_mcc=incl)
        if not incl and not a.start_2015 and years:
            d = d[d.in_main]
        if extra:
            o = pd.read_parquet(os.path.join(ek.P["features"], "oracle_day.parquet"))
            d = d.merge(o, on=["fips", "day"], how="left")
            d[extra] = d[extra].fillna(0).astype("float32")
        return d
    tr, val, test = get("train", a.train_years), get("val", a.val_years), get("test", a.test_years)
    if a.exclude_region:
        tr = tr[region_of(tr.fips) != a.exclude_region]
        test = test[region_of(test.fips) == a.exclude_region]
        val = val[region_of(val.fips) != a.exclude_region]     # early stopping never sees the held-out region
    return cols + extra, tr.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def final(a):
    tag = f"{a.model}_{a.fs.replace('+', '_')}"
    bj = json.load(open(os.path.join(OUT, f"best_{a.params_from or tag}.json")))
    best = bj["best_params"]
    custom = any([a.train_years, a.val_years, a.test_years, a.exclude_region, a.include_bad_mcc, a.oracle, a.start_2015])
    if custom:
        cols, tr, val, test = custom_data(a, ek.feature_sets()[a.fs])
    else:
        cols, tr, val, test = data(a.fs, label=a.label)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    t0 = time.time()
    if a.fixed_iters_from:
        a.fixed_iters = int(json.load(open(os.path.join(ek.CARDS, f"{a.fixed_iters_from}.json")))["params"]["iters"])
    if a.fixed_iters and a.model == "lgbm":      # no untouched validation period (rolling origin): fixed rounds
        import lightgbm as lgb
        p = {"objective": "binary", "verbosity": -1, "num_threads": threads, "seed": SEED, "bagging_freq": 1,
             "max_bin": 255, **best}
        m = lgb.train(p, lgb.Dataset(tr[cols].to_numpy(np.float32), tr.y.values), num_boost_round=a.fixed_iters)
        m.best_iteration = a.fixed_iters
        it = a.fixed_iters
    else:
        m, it = FIT[a.model](best, tr[cols].to_numpy(np.float32), tr.y.values, val[cols].to_numpy(np.float32),
                             val.y.values, threads)
    fit_min = (time.time() - t0) / 60
    val["score"] = predict(a.model, m, val[cols].to_numpy(np.float32))
    test["score"] = predict(a.model, m, test[cols].to_numpy(np.float32))
    mid = a.model_id or (a.model if a.label == "main" else f"{a.model}_{a.label}")
    mid_fs = a.model_id if (a.model_id and custom) else f"{mid}__{a.fs.replace('+', '_')}"
    ek.finish(mid_fs, val, test, probabilistic=True, params={**best, "iters": it, "features": a.fs, "n_features": len(cols),
              "label": a.label, "params_from": a.params_from or tag}, fit_minutes=fit_min)
    os.makedirs(OUT, exist_ok=True)
    if a.model == "lgbm":
        m.save_model(os.path.join(OUT, f"{mid_fs}.txt"))
        imp = pd.DataFrame({"feature": cols, "gain": m.feature_importance("gain")}).sort_values("gain", ascending=False)
        imp.to_csv(os.path.join(OUT, f"importance_{mid_fs}.csv"), index=False)


def oof(a):
    """LightGBM logits for the stacked model: leave-one-year-out inside the training years for training rows, and
    the model fit on all training years for validation and test rows. Same tuned parameters as the final LightGBM."""
    best = json.load(open(os.path.join(OUT, f"best_lgbm_{a.fs.replace('+', '_')}.json")))["best_params"]
    cols, tr, val, test = data(a.fs)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    Xv = val[cols].to_numpy(np.float32)
    parts = []
    for yr in sorted(tr.year.unique()):
        fit_rows, held = tr[tr.year != yr], tr[tr.year == yr]
        # early stopping on the validation years (never on the held-out training year)
        m, it = fit_lgbm(best, fit_rows[cols].to_numpy(np.float32), fit_rows.y.values, Xv, val.y.values, threads)
        p = m.predict(held[cols].to_numpy(np.float32), num_iteration=m.best_iteration)
        parts.append(held[["fips", "day"]].assign(prob=p))
        print("oof year", yr, it, flush=True)
    m, it = fit_lgbm(best, tr[cols].to_numpy(np.float32), tr.y.values, Xv, val.y.values, threads)
    for d in (val, test):
        parts.append(d[["fips", "day"]].assign(prob=m.predict(d[cols].to_numpy(np.float32), num_iteration=m.best_iteration)))
    o = pd.concat(parts, ignore_index=True)
    p = o.prob.clip(1e-6, 1 - 1e-6)
    o["logit"] = np.log(p / (1 - p)).astype("float32")
    o[["fips", "day", "logit"]].to_parquet(os.path.join(OUT, "lgbm_oof_logits.parquet"), index=False)
    print("OOF written", len(o), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tune", "final", "oof"])
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "xgb", "catboost"])
    ap.add_argument("--fs", default="local+nbr", choices=["local", "local+nbr"])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--label", default="main")
    ap.add_argument("--params-from", default=None, help="tag of best_*.json to reuse (e.g. lgbm_local_nbr)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--train-years", default=None)
    ap.add_argument("--val-years", default=None)
    ap.add_argument("--test-years", default=None)
    ap.add_argument("--exclude-region", default=None)
    ap.add_argument("--include-bad-mcc", action="store_true")
    ap.add_argument("--start-2015", action="store_true")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--fixed-iters", type=int, default=0)
    ap.add_argument("--fixed-iters-from", default=None, help="model card whose boosting rounds are reused")
    a = ap.parse_args()
    {"tune": tune, "final": final, "oof": oof}[a.what](a)
