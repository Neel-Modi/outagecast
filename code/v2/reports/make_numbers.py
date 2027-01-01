r"""Build LaTeX number macros and table rows for the v2 reports from results/v2/metrics.json.

Every number in the proposal and Week 6 report comes from here (CLAUDE.md rule 4).
Missing values render as a red "??" so an unfinished number can never pass as real.

usage (from the project folder):
    python code/v2/reports/make_numbers.py --metrics results/v2/metrics.json --out reports/generated
writes:
    reports/generated/numbers.tex          \newcommand macros (\NAPHGSTGN, \NRowsTotal, ...)
    reports/generated/tab_main_rows.tex    rows of the main results table
    reports/generated/tab_ablation_rows.tex
    reports/generated/tab_labels_rows.tex
    reports/generated/tab_breakdown_rows.tex   season and region rows (test years)
    reports/generated/MISSING.txt          every macro that is still ?? (empty when complete)

The metrics.json schema is defined in prompts/CC_V2_RESULTS_CONTRACT.md.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

# ---------------------------------------------------------------------------
# Facts already measured on Delta in v1 steps S04 and S05 (raw data, unchanged in v2).
# Source files are in results/ of this folder. metrics.json may override any of them.
KNOWN = {
    "data.raw_files": (1084, "results/MANIFEST.csv (row count)"),
    "data.raw_gb": (25.7, "results/MANIFEST.csv (sum of bytes = 25,684,343,834)"),
    "data.eaglei_records_all": (249316543, "results/quality/D1_volume_year.csv (sum of rows, 2014-2025)"),
    "data.eaglei_records_2017on": (221381902, "results/quality/D1_volume_year.csv (sum of rows, 2017-2025)"),
    "data.spikes_per_year_min": (4426, "results/quality/D1_spikes.csv (2015-2025)"),
    "data.spikes_per_year_max": (6192, "results/quality/D1_spikes.csv (2015-2025)"),
    "data.largest_spike": (1328310, "results/quality/D1_spikes.csv (2024, Harris County TX)"),
    "data.coverage_2016": (0.863, "results/quality/D1_coverage_mcc.csv"),
    "data.coverage_2017": (0.973, "results/quality/D1_coverage_mcc.csv"),
    "data.coverage_2025": (0.9908441815908441, "results/quality/D1_coverage_mcc.csv (2025 share_mcc_present)"),
    "data.bad_mcc_counties": (174, "results/target/T_badmcc_counties.csv"),
    # S06 target study (job 22771042): spike-removed county-days 2015-01-01 to 2025-12-30, local days
    "data.s06_county_days": (12986961, "results/target/T_positives_overall.csv (county_days)"),
    "data.s06_issue_share_peak5": (0.2198014041212325, "results/target/T_share_positives_with_data_issue.csv (T4)"),
    "data.s06_issue_share_t1": (0.15669342025968333, "results/target/T_share_positives_with_data_issue.csv (T1)"),
    "data.s06_peak5_rate_2017": (0.01579346550343419, "results/target/T_rate_by_year.csv (T4, 2017)"),
    "data.s06_peak5_rate_2024": (0.029114037445131236, "results/target/T_rate_by_year.csv (T4, 2024)"),
    "data.s06_local_only_share_peak5": (41683 / (41683 + 245159), "results/target/T_local_vs_utc_T4.csv (only_local / local positives)"),
    # S05 known-event check (Irma, Florida, 2017-09-11 19:00 UTC)
    "data.irma_peak_with_spike": (9736872, "results/quality/D1_events_peak.csv (irma_FL)"),
    "data.irma_sum_at_peak_hour": (5854542, "results/quality/D1_probe_irma_dec31.txt"),
}

MODELS = [  # (json id, macro suffix, table label, group)
    ("persistence", "Persist", "Persistence", "Baseline"),
    ("climatology", "Clim", "County-month climatology", "Baseline"),
    ("avg30", "Avg", "30-day average", "Baseline"),
    ("logreg", "LogReg", "Logistic regression", "Baseline"),
    ("dtree", "DTree", "Decision tree", "Baseline"),
    ("rf", "RF", "Random forest", "Baseline"),
    ("lgbm", "LGBM", "LightGBM", "Recent"),
    ("xgb", "XGB", "XGBoost", "Recent"),
    ("catboost", "Cat", "CatBoost", "Recent"),
    ("mlp", "MLP", "MLP", "Recent"),
    ("tabm", "TabM", "TabM", "Recent"),
    ("gru", "GRU", "GRU (no graph, no gate)", "Recent"),
    ("sage", "SAGE", "GraphSAGE", "Recent"),
    ("gat", "GAT", "GAT", "Recent"),
    ("hgstgn", "HGSTGN", "HG-STGN (ours)", "Ours"),
    ("hgstgn_b", "HGSTGNB", "HG-STGN+B (ours)", "Ours"),
    ("ensemble", "Ens", "HG-STGN + LightGBM ensemble (ours)", "Ours"),
]
ABLATIONS = [
    ("full", "Full", "HG-STGN (full)"),
    ("no_graph", "NoGraph", "without graph layers"),
    ("no_gate", "NoGate", "without hazard gate (one expert)"),
    ("no_temporal", "NoTemporal", "without history encoder (last 24 h only)"),
    ("no_fcst", "NoFcst", "without day-ahead hazard inputs"),
    ("no_aux", "NoAux", "without magnitude loss"),
    ("gat", "GATvar", "GAT instead of GraphSAGE layers"),
    ("plus_b", "PlusB", "plus boosted-tree input (HG-STGN+B)"),
]
LABELS = [
    ("main", "Main", r"$\geq$5\% for $\geq$1 h (headline)"),
    ("peak5", "PeakFive", r"$\geq$5\% at a snapshot (v1 rule)"),
    ("t1", "TOne", r"$\geq$0.1\% for $\geq$8 h (Do \emph{et al.})"),
    ("t2", "TTwo", r"$>$800 and $>$4\% for $\geq$6 h (OutageDiT)"),
]
METRICS = [("pr_auc", "AP", 3), ("pr_auc_lo", "APlo", 3), ("pr_auc_hi", "APhi", 3), ("roc_auc", "ROC", 3),
           ("brier", "Brier", 4), ("p_at_1pct", "Ptop", 3), ("r_at_1pct", "Rtop", 3), ("f1", "Fone", 3)]

TBD = r"\tbd"


def get(d: dict, path: str) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return None
        cur = cur[k]
    return cur


def fmt(v, kind: str) -> str:
    if v is None:
        return TBD
    if kind == "int":
        return f"{int(round(v)):,}"
    if kind.startswith("f"):
        return f"{float(v):.{int(kind[1:])}f}"
    if kind == "pct0":
        return f"{100 * float(v):.0f}\\%"
    if kind == "pct1":
        return f"{100 * float(v):.1f}\\%"
    if kind == "pct2":
        return f"{100 * float(v):.2f}\\%"
    if kind == "str":
        return str(v)
    if kind == "word":          # small counts written as words in prose (IEEE style)
        n = int(round(v))
        words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
        return words[n] if 0 <= n <= 10 else f"{n:,}"
    if kind == "Word":          # the same, capitalized for the start of a sentence
        return fmt(v, "word").capitalize()
    if kind == "ord":
        n = int(round(v))
        suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suf}"
    raise ValueError(kind)


class Builder:
    def __init__(self, m: dict):
        self.m = m
        self.lines: list[str] = []
        self.missing: list[str] = []

    def val(self, path: str):
        v = get(self.m, path)
        if v is None and path in KNOWN:
            v = KNOWN[path][0]
        return v

    def add(self, name: str, path: str | None, kind: str, value: Any = None) -> None:
        v = value if path is None else self.val(path)
        s = fmt(v, kind)
        if s == TBD:
            self.missing.append(f"\\{name}  <- {path}")
        self.lines.append(f"\\newcommand{{\\{name}}}{{{s}\\xspace}}")


def _csv(path: str):
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def extra_values(results: str | None):
    """(macro, value, kind, source) from v2 result files other than metrics.json (final pass, D-029).
    A missing file gives None values, so the macro renders as ?? and is listed in MISSING.txt."""
    rows: list[tuple[str, Any, str, str]] = []

    def src(rel):
        return os.path.join(results, rel) if results else rel

    def ok(rel):
        return results is not None and os.path.exists(src(rel))

    # EDA, 2017 to 2025, main scope (C4 job 22950592)
    rel = "eda/rate_by_region.csv"
    d = {r["region"]: float(r["rate"]) for r in _csv(src(rel))} if ok(rel) else {}
    for reg in ("South", "Northeast", "Midwest", "West"):
        rows.append((f"NRateRegion{reg}", d.get(reg), "pct2", f"results/v2/{rel}"))
    rel = "eda/rate_by_size.csv"
    d = {r["size_bin"].split(" ", 1)[1]: float(r["rate_main"]) for r in _csv(src(rel))} if ok(rel) else {}
    for key, suf in (("<5k", "Small"), ("5k-20k", "Mid"), ("20k-100k", "Large"), ("100k+", "Huge")):
        rows.append((f"NRateSize{suf}", d.get(key), "pct2", f"results/v2/{rel}"))
    rel = "eda/rate_by_year.csv"
    d = {r["year"]: float(r["rate"]) for r in _csv(src(rel))} if ok(rel) else {}
    rows.append(("NRateYearSeventeen", d.get("2017"), "pct2", f"results/v2/{rel}"))
    rows.append(("NRateYearTwentyFour", d.get("2024"), "pct2", f"results/v2/{rel}"))
    rel = "eda/rate_by_month.csv"
    d = {int(r["month"]): float(r["rate"]) for r in _csv(src(rel))} if ok(rel) else {}
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December"]
    hi = max(d, key=d.get) if d else None
    lo = min(d, key=d.get) if d else None
    rows.append(("NMonthHigh", months[hi - 1] if hi else None, "str", f"results/v2/{rel}"))
    rows.append(("NMonthHighRate", d.get(hi), "pct1", f"results/v2/{rel}"))
    rows.append(("NMonthLow", months[lo - 1] if lo else None, "str", f"results/v2/{rel}"))
    rows.append(("NMonthLowRate", d.get(lo), "pct1", f"results/v2/{rel}"))
    rel = "eda/largest_days.csv"
    d = _csv(src(rel)) if ok(rel) else []
    for i, suf in enumerate(("One", "Two", "Three")):
        r = d[i] if len(d) > i else {}
        rows.append((f"NBigDay{suf}", r.get("day"), "str", f"results/v2/{rel}"))
        rows.append((f"NBigDay{suf}N", float(r["counties_major"]) if r else None, "int", f"results/v2/{rel}"))
    rel = "eda/spatial_clustering.csv"
    d = _csv(src(rel))[0] if ok(rel) else {}
    rows.append(("NDaysTenPlus", float(d["days_with_10plus"]) if d else None, "int", f"results/v2/{rel}"))
    rows.append(("NMedianCountiesPerDay", float(d["median_counties_per_day"]) if d else None, "int", f"results/v2/{rel}"))
    # Harris County, Texas, Hurricane Beryl (C1 case study, job 22803319)
    rel = "labels/case_harris_beryl_days.csv"
    d = {r["day"]: r for r in _csv(src(rel))} if ok(rel) else {}
    r = d.get("2024-07-08", {})
    rows.append(("NHarrisPeak", float(r["peak"]) if r else None, "int", f"results/v2/{rel}"))
    rows.append(("NHarrisShare", float(r["peak_share"]) if r else None, "pct0", f"results/v2/{rel}"))
    rows.append(("NHarrisMajorDays", sum(v["y_main"] == "true" for v in d.values()) if d else None, "int",
                 f"results/v2/{rel}"))
    # C2 outlook overlay choice and training-year lift (job 22950589)
    rel = "hazards/outlook_share_choice.json"
    d = json.load(open(src(rel))) if ok(rel) else {}
    for k, suf in (("spc", "SPC"), ("ero", "ERO")):
        share = int(d[k].rsplit("_a", 1)[1]) / 100 if k in d else None
        rows.append((f"NOutlookShare{suf}", share, "pct0", f"results/v2/{rel}"))
    rel = "hazards/warning_lift_train.csv"
    d = [r for r in _csv(src(rel)) if r["family"] == "spc_day2_outlook"] if ok(rel) else []
    lv = {int(r["level"]): float(r["rate"]) for r in d}
    rows.append(("NSPCRateNone", lv.get(0), "pct1", f"results/v2/{rel}"))
    rows.append(("NSPCRateMod", lv.get(5), "pct1", f"results/v2/{rel}"))
    # C6 error analysis, test years (job 22950606)
    rel = "analysis/by_season.csv"
    d = {r["season"]: r for r in _csv(src(rel))} if ok(rel) else {}
    for s, suf in (("SON", "Fall"), ("JJA", "Summer"), ("DJF", "Winter"), ("MAM", "Spring")):
        r = d.get(s, {})
        rows.append((f"NSeason{suf}HG", float(r["hgstgn"]) if r else None, "f3", f"results/v2/{rel}"))
        rows.append((f"NSeason{suf}LGBM", float(r["lgbm"]) if r else None, "f3", f"results/v2/{rel}"))
    rel = "analysis/by_region.csv"
    d = {r["region"]: r for r in _csv(src(rel))} if ok(rel) else {}
    for reg in ("South", "Northeast", "Midwest", "West"):
        r = d.get(reg, {})
        rows.append((f"NTestRegion{reg}HG", float(r["hgstgn"]) if r else None, "f3", f"results/v2/{rel}"))
        rows.append((f"NTestRegion{reg}LGBM", float(r["lgbm"]) if r else None, "f3", f"results/v2/{rel}"))
    rel = "analysis/by_size_bin.csv"
    d = {r["size_bin"]: r for r in _csv(src(rel))} if ok(rel) else {}
    r = d.get("100k+", {})
    rows.append(("NTestHugeRate", float(r["rate"]) if r else None, "pct2", f"results/v2/{rel}"))
    rows.append(("NTestHugeHG", float(r["hgstgn"]) if r else None, "f2", f"results/v2/{rel}"))
    r = d.get("<5k", {})
    rows.append(("NTestSmallHG", float(r["hgstgn"]) if r else None, "f2", f"results/v2/{rel}"))
    rel = "analysis/shap_lgbm.csv"
    d = {r["feature"]: float(r["mean_abs_shap"]) for r in _csv(src(rel))} if ok(rel) else {}
    for feat, suf in (("avg30", "AvgThirty"), ("st_log_mcc", "LogMCC"), ("nbr_mean_spc_d2", "NbrSPC"),
                      ("spc_d2", "OwnSPC"), ("clim", "Clim"), ("st_log_cust_density", "Density")):
        rows.append((f"NShap{suf}", d.get(feat), "f3", f"results/v2/{rel}"))
    rank = sorted(d, key=d.get, reverse=True)
    rows.append(("NShapRankNbrSPC", (rank.index("nbr_mean_spc_d2") + 1) if "nbr_mean_spc_d2" in rank else None, "ord",
                 f"results/v2/{rel}"))
    rows.append(("NShapRankOwnSPC", (rank.index("spc_d2") + 1) if "spc_d2" in rank else None, "ord", f"results/v2/{rel}"))
    rel = "analysis/worst_misses.csv"
    d = _csv(src(rel)) if ok(rel) else []
    rows.append(("NMissN", len(d) if d else None, "int", f"results/v2/{rel}"))
    rows.append(("NMissHuge", sum(r["size_bin"] == "100k+" for r in d) if d else None, "int", f"results/v2/{rel}"))
    rows.append(("NMissWestNE", sum(r["region"] in ("West", "Northeast") for r in d) if d else None, "int",
                 f"results/v2/{rel}"))
    rows.append(("NMissNoProduct", sum(r["dom"] == "none" for r in d) if d else None, "int", f"results/v2/{rel}"))
    rows.append(("NMissIssue", sum(r["data_issue"] == "True" for r in d) if d else None, "word", f"results/v2/{rel}"))
    rows.append(("NMissIssueCap", sum(r["data_issue"] == "True" for r in d) if d else None, "Word", f"results/v2/{rel}"))
    rows.append(("NMissCounties", len({r["fips"] for r in d}) if d else None, "word", f"results/v2/{rel}"))
    rows.append(("NMissNoProductW", sum(r["dom"] == "none" for r in d) if d else None, "word", f"results/v2/{rel}"))
    rows.append(("NMissShareMin", min(float(r["peak_share"]) for r in d) if d else None, "pct0", f"results/v2/{rel}"))
    rows.append(("NMissShareMax", max(float(r["peak_share"]) for r in d) if d else None, "pct0", f"results/v2/{rel}"))
    rel = "analysis/worst_false_alarms.csv"
    d = _csv(src(rel)) if ok(rel) else []
    rows.append(("NFalseN", len(d) if d else None, "int", f"results/v2/{rel}"))
    rows.append(("NFalseTOne", sum(r["y_t1"] == "True" for r in d) if d else None, "word", f"results/v2/{rel}"))
    rows.append(("NFalseSmall", sum(r["size_bin"] != "100k+" for r in d) if d else None, "int", f"results/v2/{rel}"))
    rows.append(("NFalseMinScore", min(float(r["s_hgstgn"]) for r in d) if d else None, "f2", f"results/v2/{rel}"))
    rel = "features/feature_sets.json"
    d = json.load(open(src(rel))) if ok(rel) else {}
    rows.append(("NFeatLocal", len(d["local"]) if "local" in d else None, "int", f"results/v2/{rel}"))
    # model card of HG-STGN: test AP of the seed-averaged probability (the curve plotted in fig_pr_curves)
    rel = "models/hgstgn.json"
    d = json.load(open(src(rel))) if ok(rel) else {}
    rows.append(("NAPHGSeedMean", d.get("seed_mean_prob_pr_auc"), "f3", f"results/v2/{rel}"))
    rows.append(("NHGSeedSD", d.get("pr_auc_sd"), "f4", f"results/v2/{rel}"))
    runs = (d.get("params") or {}).get("seed_runs") or []
    rows.append(("NHGMinPerSeed", (sum(r["sec"] for r in runs) / len(runs) / 60) if runs else None, "f0",
                 f"results/v2/{rel}"))
    return rows


def build(m: dict, out: str, results: str | None = None) -> list[str]:
    b = Builder(m)
    # --- data -------------------------------------------------------------
    for name, path, kind in [
        ("NRawFiles", "data.raw_files", "int"), ("NRawGB", "data.raw_gb", "f1"),
        ("NEagleRecords", "data.eaglei_records_all", "int"), ("NEagleRecordsUsed", "data.eaglei_records_2017on", "int"),
        ("NSpikeMin", "data.spikes_per_year_min", "int"), ("NSpikeMax", "data.spikes_per_year_max", "int"),
        ("NLargestSpike", "data.largest_spike", "int"), ("NCovSixteen", "data.coverage_2016", "pct1"),
        ("NCovSeventeen", "data.coverage_2017", "pct1"), ("NCovTwentyFive", "data.coverage_2025", "pct1"),
        ("NBadMCC", "data.bad_mcc_counties", "int"),
        ("NCounties", "data.n_counties", "int"), ("NDays", "data.n_days", "int"), ("NRowsTotal", "data.n_rows", "int"),
        ("NRowsTrain", "data.train.rows", "int"), ("NRowsVal", "data.val.rows", "int"), ("NRowsTest", "data.test.rows", "int"),
        ("NPosTrain", "data.train.pos", "int"), ("NPosVal", "data.val.pos", "int"), ("NPosTest", "data.test.pos", "int"),
        ("NRateTrain", "data.train.rate", "pct2"), ("NRateVal", "data.val.rate", "pct2"), ("NRateTest", "data.test.rate", "pct2"),
        ("NRateAll", "data.rate_all", "pct2"), ("NFeatTab", "data.n_features_tabular", "int"),
        ("NFeatHist", "data.n_hist_feat", "int"), ("NFeatFcst", "data.n_fcst_feat", "int"), ("NFeatStatic", "data.n_static_feat", "int"),
        ("NEdges", "data.graph_edges", "int"), ("NWarnRecords", "data.warning_records_used", "int"),
        ("NSpikesRemoved", "data.spikes_removed", "int"), ("NHazardFamilies", "data.n_hazard_families", "int"),
        ("NWarnZoneMatch", "data.warning_zone_match_rate", "pct1"),
        ("NLiftAnyWarning", "data.lift_any_warning", "f1"), ("NRateWarned", "data.rate_given_warning", "pct1"),
        ("NRateNotWarned", "data.rate_given_no_warning", "pct1"), ("NShareMajorWarned", "data.share_major_with_warning", "pct1"),
        ("NTableGB", "data.table_gb", "f1"),
        ("NSixCountyDays", "data.s06_county_days", "int"), ("NSixIssuePeakFive", "data.s06_issue_share_peak5", "pct1"),
        ("NSixIssueTOne", "data.s06_issue_share_t1", "pct1"), ("NSixRateSeventeen", "data.s06_peak5_rate_2017", "pct2"),
        ("NSixRateTwentyFour", "data.s06_peak5_rate_2024", "pct2"), ("NSixLocalShift", "data.s06_local_only_share_peak5", "pct1"),
        ("NIrmaSpike", "data.irma_peak_with_spike", "int"), ("NIrmaClean", "data.irma_sum_at_peak_hour", "int"),
    ]:
        b.add(name, path, kind)
    # --- models -----------------------------------------------------------
    for mid, suf, _, _ in MODELS:
        for key, pre, nd in METRICS:
            b.add(f"N{pre}{suf}", f"models.{mid}.{key}", f"f{nd}")
        b.add(f"NMin{suf}", f"models.{mid}.fit_minutes", "f1")
    for aid, suf, _ in ABLATIONS:
        b.add(f"NAbl{suf}", f"ablations.{aid}.pr_auc", "f3")
        b.add(f"NAblLo{suf}", f"ablations.{aid}.pr_auc_lo", "f3")
        b.add(f"NAblHi{suf}", f"ablations.{aid}.pr_auc_hi", "f3")
    for lid, suf, _ in LABELS:
        b.add(f"NLabRate{suf}", f"labels.{lid}.rate", "pct2")
        b.add(f"NLabPos{suf}", f"labels.{lid}.positives", "int")
        b.add(f"NLabIssue{suf}", f"labels.{lid}.share_with_data_issue", "pct1")
        b.add(f"NLabAP{suf}", f"labels.{lid}.hgstgn_pr_auc", "f3")
        b.add(f"NLabAPgb{suf}", f"labels.{lid}.lgbm_pr_auc", "f3")
    # --- oracle, robustness, compute ----------------------------------------
    for name, path, kind in [
        ("NAPOracleLGBM", "oracle.lgbm.pr_auc", "f3"), ("NAPOracleHGSTGN", "oracle.hgstgn.pr_auc", "f3"),
        ("NOracleGap", "oracle.gap_share", "pct1"),
        ("NRollMin", "robustness.rolling.hgstgn_min", "f3"), ("NRollMax", "robustness.rolling.hgstgn_max", "f3"),
        ("NRollWinsLGBM", "robustness.rolling.years_hgstgn_beats_lgbm", "int"), ("NRollYears", "robustness.rolling.n_years", "int"),
        ("NRegionMin", "robustness.region_holdout.hgstgn_min", "f3"), ("NRegionMax", "robustness.region_holdout.hgstgn_max", "f3"),
        ("NCPUHours", "compute.cpu_hours", "f1"), ("NGPUHours", "compute.gpu_hours", "f1"),
        ("NPipelineMin", "compute.pipeline_minutes", "f1"), ("NParamsHGSTGN", "compute.hgstgn_params", "int"),
        ("NBestModel", "summary.best_model_label", "str"), ("NBestAP", "summary.best_pr_auc", "f3"),
        ("NGainOverLGBM", "summary.hgstgn_gain_over_lgbm", "pct1"), ("NTimesPersist", "summary.hgstgn_over_persistence", "f1"),
        ("NTimesBase", "summary.hgstgn_over_base_rate", "f1"),
    ]:
        b.add(name, path, kind)
    # --- final pass (D2, D-029): more macros from metrics.json ------------------
    for name, path, kind in [
        ("NDipsRemoved", "data.dips_removed", "int"), ("NPosAllMain", "labels.main.positives_all", "int"),
        ("NWarnZoneMatchTwo", "data.warning_zone_match_rate", "pct2"),
        ("NGPUNodeCPUHours", "compute.gpu_node_cpu_hours", "f0"), ("NJobs", "compute.jobs", "int"),
        ("NSensFifteenHG", "robustness.sens2015_hgstgn", "f3"), ("NSensFifteenLGBM", "robustness.sens2015_lgbm", "f3"),
        ("NSensBadHG", "robustness.sensbad_hgstgn", "f3"), ("NSensBadLGBM", "robustness.sensbad_lgbm", "f3"),
        ("NEnsWLGBM", "models.ensemble.params.w_lgbm", "f2"),
        ("NHGWidth", "models.hgstgn.params.d_model", "int"), ("NHGExperts", "models.hgstgn.params.n_experts", "int"),
        ("NHGLayers", "models.hgstgn.params.n_gnn_layers", "int"), ("NHGHist", "models.hgstgn.params.hist_len", "int"),
        ("NHGPosWeight", "models.hgstgn.params.loss.pos_weight", "f0"), ("NHGLamMag", "models.hgstgn.params.loss.lambda_mag", "f2"),
        ("NHGLamBal", "models.hgstgn.params.loss.lambda_bal", "f2"), ("NHGDropout", "models.hgstgn.params.dropout", "f2"),
    ]:
        b.add(name, path, kind)
    for mid, suf, _, _ in MODELS:
        b.add(f"NValAP{suf}", f"models.{mid}.val_pr_auc", "f3")
    for mid, suf in (("lgbm", "LGBM"), ("xgb", "XGB"), ("catboost", "Cat")):
        loc = get(m, f"models.{mid}.params.pr_auc_by_feature_set.local")
        nbr = get(m, f"models.{mid}.params.pr_auc_by_feature_set.local_nbr")
        b.add(f"NAPLocal{suf}", None, "f3", loc)
        b.add(f"NNbrGain{suf}", None, "f3", None if loc is None or nbr is None else nbr - loc)
    full = get(m, "ablations.full.pr_auc")
    for aid, suf, _ in ABLATIONS:
        v = get(m, f"ablations.{aid}.pr_auc")
        b.add(f"NAblCost{suf}", None, "f3", None if v is None or full is None else full - v)
    hg, lg, en = (get(m, f"models.{k}.pr_auc") for k in ("hgstgn", "lgbm", "ensemble"))
    hgb = get(m, "models.hgstgn_b.pr_auc")
    b.add("NDiffHGLGBM", None, "f3", None if hg is None or lg is None else hg - lg)
    b.add("NDiffEnsLGBM", None, "f3", None if en is None or lg is None else en - lg)
    b.add("NDiffHGBLGBM", None, "f3", None if hgb is None or lg is None else hgb - lg)
    # ensemble against the seed-averaged HG-STGN it is built from (verifier H1); the card is in results/v2/models
    card = os.path.join(results, "models", "hgstgn.json") if results else None
    hsm = json.load(open(card)).get("seed_mean_prob_pr_auc") if card and os.path.exists(card) else None
    b.add("NDiffEnsHGSeed", None, "f3", None if en is None or hsm is None else en - hsm)
    b.lines[-1] += "  % <- metrics.json models.ensemble and results/v2/models/hgstgn.json"
    # Brier score of a constant forecast at the test base rate, and Brier skill against the climatology baseline (M11)
    rt = get(m, "data.test.rate")
    b.add("NBrierConst", None, "f4", None if rt is None else rt * (1 - rt))
    bc = get(m, "models.climatology.brier")
    for mid, suf in (("lgbm", "LGBM"), ("ensemble", "Ens"), ("hgstgn", "HGSTGN")):
        bm = get(m, f"models.{mid}.brier")
        b.add(f"NBSS{suf}", None, "pct0", None if bm is None or not bc else 1 - bm / bc)
    # rolling-origin margins of HG-STGN over LightGBM (M4)
    per = get(m, "robustness.rolling.per_year") or {}
    diffs = {y: v["hgstgn"] - v["lgbm"] for y, v in per.items() if v.get("hgstgn") is not None and v.get("lgbm") is not None}
    b.add("NRollMarginMin", None, "f3", min(diffs.values()) if diffs else None)
    b.add("NRollMarginMax", None, "f3", max(diffs.values()) if diffs else None)
    # by-hazard leads of HG-STGN over LightGBM (M2)
    for fam, suf in (("tropical", "Trop"), ("flood", "Flood"), ("winter_ice", "Winter"), ("convective", "Conv")):
        h, l = get(m, f"by_hazard.{fam}.hgstgn"), get(m, f"by_hazard.{fam}.lgbm")
        b.add(f"NHzGain{suf}", None, "f3", None if h is None or l is None else h - l)
    # small counts as words for prose (L10)
    for name, path in (("NHazardFamiliesW", "data.n_hazard_families"), ("NHGExpertsW", "models.hgstgn.params.n_experts"),
                       ("NHGLayersW", "models.hgstgn.params.n_gnn_layers"), ("NRollYearsW", "robustness.rolling.n_years"),
                       ("NRollWinsLGBMW", "robustness.rolling.years_hgstgn_beats_lgbm")):
        b.add(name, path, "word")
    gap = get(m, "oracle.gap_share")
    b.add("NOracleKeep", None, "pct0", None if gap is None else 1 - gap)
    nc = get(m, "data.n_counties")
    b.add("NTopPerDay", None, "int", None if nc is None else 0.01 * nc)
    pt, pp = get(m, "models.persistence.r_at_1pct"), get(m, "models.ensemble.r_at_1pct")
    b.add("NRtopRatioEnsPersist", None, "f1", None if pt in (None, 0) or pp is None else pp / pt)
    for name, path in (("NRtopEnsPct", "models.ensemble.r_at_1pct"), ("NPtopEnsPct", "models.ensemble.p_at_1pct"),
                       ("NRtopPersistPct", "models.persistence.r_at_1pct"), ("NRtopHGPct", "models.hgstgn.r_at_1pct"),
                       ("NPtopHGPct", "models.hgstgn.p_at_1pct")):
        b.add(name, path, "pct1")
    FAM = {"none": "None", "wind": "Wind", "winter_ice": "Winter", "tropical": "Trop", "flood": "Flood", "heat": "Heat",
           "cold": "Cold", "fire": "Fire", "convective": "Conv"}
    for fam, suf in FAM.items():
        b.add(f"NHz{suf}HG", f"by_hazard.{fam}.hgstgn", "f3")
        b.add(f"NHz{suf}LGBM", f"by_hazard.{fam}.lgbm", "f3")
        b.add(f"NHz{suf}Rate", f"by_hazard.{fam}.rate", "pct1")
        b.add(f"NHz{suf}Pos", f"by_hazard.{fam}.n_days_pos", "int")
        b.add(f"NHz{suf}Days", f"by_hazard.{fam}.county_days", "int")
        b.add(f"NHz{suf}HGlo", f"by_hazard.{fam}.hgstgn_lo", "f2")
        b.add(f"NHz{suf}HGhi", f"by_hazard.{fam}.hgstgn_hi", "f2")
    npos, ptest = get(m, "by_hazard.none.n_days_pos"), get(m, "labels.main.positives")
    b.add("NShareNoProduct", None, "pct0", None if npos is None or not ptest else npos / ptest)
    gates = get(m, "gate_by_hazard") or {}
    conv = sorted(gates.get("convective", []), reverse=True)
    b.add("NGateConvA", None, "f2", conv[0] if conv else None)
    b.add("NGateConvB", None, "f2", conv[1] if len(conv) > 1 else None)
    b.add("NGateConvTop", None, "pct0", (conv[0] + conv[1]) if len(conv) > 1 else None)
    others = [w for fam, ws in gates.items() if fam not in ("convective", "none") for w in ws]
    b.add("NGateOtherMin", None, "f2", min(others) if others else None)
    b.add("NGateOtherMax", None, "f2", max(others) if others else None)
    b.add("NGateFlat", None, "f3", (1 / len(conv)) if conv else None)
    for yr in ("2022", "2023", "2024", "2025"):
        w = {"2022": "TwentyTwo", "2023": "TwentyThree", "2024": "TwentyFour", "2025": "TwentyFive"}[yr]
        b.add(f"NRoll{w}HG", f"robustness.rolling.per_year.{yr}.hgstgn", "f3")
        b.add(f"NRoll{w}LGBM", f"robustness.rolling.per_year.{yr}.lgbm", "f3")
    for reg in ("South", "Northeast", "Midwest", "West"):
        b.add(f"NLoro{reg}HG", f"robustness.region_holdout.per_region.{reg}.hgstgn", "f3")
        b.add(f"NLoro{reg}LGBM", f"robustness.region_holdout.per_region.{reg}.lgbm", "f3")
    # --- final pass (D2, D-029): macros from other v2 result files, read by this script --------------------
    # Each value names its file. CLAUDE.md rule 4 is kept in spirit: every number reaches the report through
    # this script from a results file pulled from Delta, never typed by hand.
    for name, value, kind, src in extra_values(results):
        b.add(name, None, kind, value)
        b.lines[-1] += f"  % <- {src}"
    # --- write --------------------------------------------------------------
    os.makedirs(out, exist_ok=True)
    head = ["% AUTO-GENERATED by code/v2/reports/make_numbers.py. Do not edit by hand.",
            "\\providecommand{\\tbd}{\\textcolor{red}{\\textbf{??}}}", "\\providecommand{\\xspace}{}"]
    with open(os.path.join(out, "numbers.tex"), "w") as fh:
        fh.write("\n".join(head + b.lines) + "\n")

    def row(cells):
        return " & ".join(cells) + r" \\"

    def best_in(col_key, ids):
        """Every model that ties for the best value at the printed precision (verifier L5)."""
        nd = 4 if col_key == "brier" else 3
        vals = {i: get(m, f"models.{i}.{col_key}") for i in ids}
        vals = {k: round(v, nd) for k, v in vals.items() if v is not None}
        if not vals:
            return set()
        best = min(vals.values()) if col_key == "brier" else max(vals.values())
        return {k for k, v in vals.items() if v == best}

    ids = [x[0] for x in MODELS]
    bold = {k: best_in(k, ids) for k in ("pr_auc", "roc_auc", "brier", "p_at_1pct", "r_at_1pct", "f1")}
    rows, group = [], None
    for mid, _, label, grp in MODELS:
        if grp != group:
            if group is not None:
                rows.append(r"\midrule")
            group = grp
        mm = get(m, f"models.{mid}") or {}
        ap = fmt(mm.get("pr_auc"), "f3")
        ci = (f"[{fmt(mm.get('pr_auc_lo'), 'f3')}, {fmt(mm.get('pr_auc_hi'), 'f3')}]"
              if mm.get("pr_auc_lo") is not None else "")
        cells = [label, (r"\textbf{" + ap + "}" if mid in bold["pr_auc"] else ap) + (r"~{\scriptsize" + ci + "}" if ci else "")]
        for k, nd in (("roc_auc", 3), ("brier", 4), ("p_at_1pct", 3), ("r_at_1pct", 3), ("f1", 3)):
            if mm.get(k) is not None:
                s = fmt(mm.get(k), f"f{nd}")
            elif mm.get("pr_auc") is not None:
                s = "n/a"          # model ran but this metric does not apply (e.g. no calibrated probability)
            else:
                s = TBD
            cells.append(r"\textbf{" + s + "}" if mid in bold.get(k, set()) else s)
        rows.append(row(cells))
    with open(os.path.join(out, "tab_main_rows.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    rows = []
    full = get(m, "ablations.full.pr_auc")
    for aid, _, label in ABLATIONS:
        a = get(m, f"ablations.{aid}") or {}
        ap = a.get("pr_auc")
        if ap is None or full is None or aid == "full":
            delta = ""
        else:       # math minus and plus signs, and a plain 0.000 when the change rounds to zero
            dv = round(ap - full, 3)
            delta = "0.000" if dv == 0 else (r"$-$" if dv < 0 else r"$+$") + f"{abs(dv):.3f}"
        rows.append(row([label, fmt(ap, "f3"), delta if delta else ("" if aid == "full" else TBD)]))
    with open(os.path.join(out, "tab_ablation_rows.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    rows = []
    for lid, _, label in LABELS:
        lab = get(m, f"labels.{lid}") or {}
        rows.append(row([label, fmt(lab.get("rate"), "pct2"), fmt(lab.get("share_with_data_issue"), "pct1"),
                         fmt(lab.get("lgbm_pr_auc"), "f3"), fmt(lab.get("hgstgn_pr_auc"), "f3")]))
    with open(os.path.join(out, "tab_labels_rows.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    # season and region breakdown on the test years (verifier M16); HG-STGN uses the seed-averaged probabilities
    rows = []
    for rel, key, items in (("analysis/by_season.csv", "season", (("DJF", "Winter (Dec to Feb)"), ("MAM", "Spring (Mar to May)"),
                                                                   ("JJA", "Summer (Jun to Aug)"), ("SON", "Fall (Sep to Nov)"))),
                            ("analysis/by_region.csv", "region", (("Northeast", "Northeast"), ("Midwest", "Midwest"),
                                                                   ("South", "South"), ("West", "West")))):
        path = os.path.join(results, rel) if results else rel
        d = {r[key]: r for r in _csv(path)} if os.path.exists(path) else {}
        if rows:
            rows.append(r"\midrule")
        for k, lab in items:
            r = d.get(k)
            if not r:
                rows.append(row([lab, TBD, TBD, TBD, TBD]))
                continue
            lg, hg = float(r["lgbm"]), float(r["hgstgn"])
            cells = [fmt(lg, "f3"), fmt(hg, "f3")]
            cells = [(r"\textbf{" + c + "}" if v == max(lg, hg) else c) for c, v in zip(cells, (lg, hg))]
            rows.append(row([lab, fmt(float(r["positives"]), "int"), fmt(float(r["rate"]), "pct2")] + cells))
    with open(os.path.join(out, "tab_breakdown_rows.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    with open(os.path.join(out, "MISSING.txt"), "w") as fh:
        fh.write("\n".join(b.missing) + ("\n" if b.missing else ""))
    return b.missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/v2/metrics.json")
    ap.add_argument("--out", default="reports/generated")
    ap.add_argument("--results", default=None,
                    help="folder with the other v2 result files (default: the folder of --metrics)")
    a = ap.parse_args()
    m = json.load(open(a.metrics)) if os.path.exists(a.metrics) else {}
    results = a.results or os.path.dirname(os.path.abspath(a.metrics))
    missing = build(m, a.out, results)
    print(f"wrote {a.out}/numbers.tex and table rows; {len(missing)} values still missing (see MISSING.txt)")


if __name__ == "__main__":
    main()
