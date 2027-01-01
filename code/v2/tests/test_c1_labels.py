"""C1 unit tests on a small synthetic EAGLE-I file: both engines must give the hand-computed answers.

Run: python -m pytest v2/tests/test_c1_labels.py -q   (from code/, v2 env)
"""
import os
import sys
from datetime import date, datetime

import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("polars")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import c1_engine_duckdb  # noqa: E402
import c1_engine_polars  # noqa: E402
from common import local_day_table, slots_in_local_day  # noqa: E402

A, B, C, F, E = "01001", "04013", "15001", "01003", "01005"   # Chicago, Phoenix, Honolulu, filler, big Chicago county
COUNTIES = pd.DataFrame({"fips": [A, B, C, F, E],
                         "zone": ["America/Chicago", "America/Phoenix", "Pacific/Honolulu", "America/Chicago",
                                  "America/Chicago"],
                         "mcc": [1000.0, 1000.0, 1000.0, 1e6, 1e5]})
GAP = "2024-03-07 16:30:00"          # national feed gap (no row from any county)


def _rows():
    rows = []
    # filler: 1 customer out at every slot 2024-03-01..2024-03-15 except the gap (never a spike, never a label)
    for ts in pd.date_range("2024-03-01", "2024-03-15 23:45", freq="15min"):
        s = ts.strftime("%Y-%m-%d %H:%M:%S")
        if s != GAP:
            rows.append((F, "1", s))

    def add(f, local_day, hhmm_vals, utc_offset_h=6):
        for hhmm, v in hhmm_vals:
            h, m = hhmm.split(":")[:2]
            sec = hhmm.split(":")[2] if hhmm.count(":") == 2 else "00"
            t = pd.Timestamp(f"{local_day} {h}:{m}:{sec}") + pd.Timedelta(hours=utc_offset_h)
            rows.append((f, v, t.strftime("%Y-%m-%d %H:%M:%S")))

    # 03-05 (CST, UTC-6): 4 slots >= 5% then an absent slot, then 3 slots -> run 1.0 h
    add(A, "2024-03-05", [("10:00", "60"), ("10:15", "60"), ("10:30", "60"), ("10:45", "60"),
                          ("11:15", "60"), ("11:30", "60"), ("11:45", "60")])
    # 03-06: a blank inside the run is skipped -> 4 counted slots = 1.0 h; a lone 5000 is a spike
    add(A, "2024-03-06", [("10:00", "60"), ("10:15", "60"), ("10:30", ""), ("10:45", "60"), ("11:00", "60"),
                          ("15:00", "5000")])
    # 03-07: national gap at 10:30 local is bridged -> 1.0 h
    add(A, "2024-03-07", [("10:00", "60"), ("10:15", "60"), ("10:45", "60"), ("11:00", "60")])
    # 03-08: a below-threshold slot breaks the 5% run (0.75 h) but not the 0.1% run (1.25 h)
    add(A, "2024-03-08", [("10:00", "60"), ("10:15", "60"), ("10:30", "60"), ("10:45", "30"), ("11:00", "60")])
    # 03-09: a 1-second offset is floored; a collision keeps the larger value
    add(A, "2024-03-09", [("10:00", "60"), ("10:15:01", "60"), ("10:15", "70"), ("10:30", "60"), ("10:45", "60")])
    # Phoenix (UTC-7): spike rule. 2000 after 50 (< 5% of 2000) with no next row = spike;
    # 2000 after 150 (>= 5%) with no next row = kept.
    add(B, "2024-03-05", [("09:00", "50"), ("09:15", "2000"), ("13:00", "150"), ("13:15", "2000")], utc_offset_h=7)
    # D-023, big county (mcc 100,000; CDT = UTC-5 after 03-10). 03-11: a one-slot dropout (dip) is skipped -> 1.0 h
    add(E, "2024-03-11", [("10:00", "6000"), ("10:15", "6000"), ("10:30", "100"), ("10:45", "6000"), ("11:00", "6000")],
        utc_offset_h=5)
    # 03-12: a real value between two dropouts is not a spike (30-min neighbours are high); both dips skipped -> 1.25 h
    add(E, "2024-03-12", [("10:00", "7000"), ("10:15", "7000"), ("10:30", "100"), ("10:45", "7000"), ("11:00", "100"),
                          ("11:15", "7000"), ("11:30", "7000")], utc_offset_h=5)
    # Honolulu (UTC-10): 23:30 local on 03-05 is 09:30 UTC on 03-06 and still belongs to 03-05
    add(C, "2024-03-05", [("23:30", "100")], utc_offset_h=10)
    return rows


@pytest.fixture(scope="module", params=["duckdb", "polars"])
def out(request, tmp_path_factory):
    d = tmp_path_factory.mktemp(request.param)
    csv = d / "eaglei_outages_2024.csv"
    pd.DataFrame(_rows(), columns=["fips_code", "customers_out", "run_start_time"]).assign(
        county="x", state="y")[["fips_code", "county", "state", "customers_out", "run_start_time"]].to_csv(csv, index=False)
    mod = c1_engine_duckdb if request.param == "duckdb" else c1_engine_polars
    st = mod.process_year(str(csv), 2024, COUNTIES, str(d))
    cd = pd.read_parquet(d / "cday_2024.parquet")
    cd["day"] = pd.to_datetime(cd.day).dt.date
    snap = pd.read_parquet(d / "snap_2024.parquet")
    return st, cd.set_index(["fips", "day"]), snap


def row(cd, f, d):
    return cd.loc[(f, date.fromisoformat(d))]


def test_run_and_absent_break(out):
    _, cd, _ = out
    r = row(cd, A, "2024-03-05")
    assert r.run_h_5pct == 1.0 and r.peak == 60 and r.hours_ge_5pct == 1.75 and r.cust_hours == 105


def test_blank_skipped_and_spike_removed(out):
    _, cd, _ = out
    r = row(cd, A, "2024-03-06")
    assert r.run_h_5pct == 1.0 and r.n_blank == 1 and r.n_spikes == 1 and r.peak == 60 and r.peak_raw == 5000


def test_national_gap_bridged(out):
    _, cd, _ = out
    assert row(cd, A, "2024-03-07").run_h_5pct == 1.0


def test_threshold_breaks_run(out):
    _, cd, _ = out
    r = row(cd, A, "2024-03-08")
    assert r.run_h_5pct == 0.75 and r.run_h_01pct == 1.25


def test_floor_and_collision(out):
    st, cd, _ = out
    r = row(cd, A, "2024-03-09")
    assert r.run_h_5pct == 1.0 and r.peak == 70
    assert st["rows_offgrid"] == 1 and st["rows_merged"] == 1 and st["keys_collided"] == 1


def test_spike_neighbour_rule(out):
    _, cd, snap = out
    s = snap[snap.fips == B].sort_values("ts")
    assert s.spike.tolist() == [False, True, False, False]
    assert row(cd, B, "2024-03-05").peak == 2000 and row(cd, B, "2024-03-05").n_spikes == 1


def test_dip_skipped(out):
    _, cd, _ = out
    r = row(cd, E, "2024-03-11")
    assert r.run_h_5pct == 1.0 and r.n_dips == 1 and r.n_spikes == 0 and r.cust_hours == 6000.0


def test_value_between_dropouts_is_not_a_spike(out):
    _, cd, snap = out
    r = row(cd, E, "2024-03-12")
    assert r.run_h_5pct == 1.25 and r.n_dips == 2 and r.n_spikes == 0 and r.peak == 7000
    s = snap[(snap.fips == E)].sort_values("ts")
    s = s[pd.to_datetime(s.day).dt.date == date(2024, 3, 12)]
    assert s.spike.tolist() == [False] * 7 and s.dip.tolist() == [False, False, True, False, True, False, False]


def test_local_day_honolulu(out):
    _, cd, snap = out
    s = snap[snap.fips == C]
    assert len(s) == 1 and pd.Timestamp(s.ts.iloc[0]) == pd.Timestamp("2024-03-06 09:30")
    assert pd.Timestamp(s.day.iloc[0]).date() == date(2024, 3, 5)


def test_stats_reconcile(out):
    st, cd, snap = out
    assert st["rows_raw"] - st["rows_bad_ts"] - st["rows_merged"] == st["keys_after_floor"]
    assert st["keys_after_floor"] - st["rows_no_zone"] == st["snap_rows"] == len(snap) == cd.n_rows.sum()
    assert st["feed_slots"] == 15 * 96 - 1   # 2024-03-01..15, minus the national gap


def test_engines_agree(tmp_path):
    csv = tmp_path / "eaglei_outages_2024.csv"
    pd.DataFrame(_rows(), columns=["fips_code", "customers_out", "run_start_time"]).assign(
        county="x", state="y")[["fips_code", "county", "state", "customers_out", "run_start_time"]].to_csv(csv, index=False)
    c1_engine_duckdb.process_year(str(csv), 2024, COUNTIES, str(tmp_path / "d"))
    c1_engine_polars.process_year(str(csv), 2024, COUNTIES, str(tmp_path / "p"))
    a = pd.read_parquet(tmp_path / "d" / "cday_2024.parquet").sort_values(["fips", "day"]).reset_index(drop=True)
    b = pd.read_parquet(tmp_path / "p" / "cday_2024.parquet").sort_values(["fips", "day"]).reset_index(drop=True)[a.columns]
    a["day"], b["day"] = pd.to_datetime(a.day), pd.to_datetime(b.day)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_dst_and_arizona():
    # spring forward 2024-03-10, fall back 2024-11-03; Arizona and Hawaii never shift
    assert slots_in_local_day(date(2024, 3, 10), "America/Chicago") == 92
    assert slots_in_local_day(date(2024, 11, 3), "America/Chicago") == 100
    assert slots_in_local_day(date(2024, 3, 10), "America/Phoenix") == 96
    assert slots_in_local_day(date(2024, 11, 3), "Pacific/Honolulu") == 96
    t = local_day_table([datetime(2024, 1, 15, 6, 30), datetime(2024, 7, 1, 6, 30)],
                        ["America/Phoenix", "America/Chicago", "America/Indiana/Indianapolis", "America/Anchorage"])
    d = {(ts.month, z): day for ts, z, day in t}
    assert d[(1, "America/Phoenix")] == date(2024, 1, 14) and d[(7, "America/Phoenix")] == date(2024, 6, 30)  # UTC-7 always
    assert d[(1, "America/Chicago")] == date(2024, 1, 15) and d[(7, "America/Chicago")] == date(2024, 7, 1)  # 00:30 / 01:30
    assert d[(7, "America/Anchorage")] == date(2024, 6, 30)  # 22:30 AKDT
