"""S05 checks on D1 (EAGLE-I). Needs RAW and WORK env vars; WORK/s05_d1.duckdb is built by quality/audit_d1.py.
Hard rules must hold. Known quirks (found in S03/S05) are pinned so that a silent change in the source fails."""
import csv
import os

import duckdb
import pytest

RAW, WORK = os.environ.get("RAW", ""), os.environ.get("WORK", "")
DB = os.path.join(WORK, "s05_d1.duckdb")
pytestmark = pytest.mark.skipif(not os.path.exists(DB), reason="run quality/audit_d1.py first")


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect(DB, read_only=True)
    yield c
    c.close()


def q(con, sql):
    return con.execute(sql).fetchall()


def test_manifest_d1_complete_and_md5():
    rows = [r for r in csv.DictReader(open(os.path.join(RAW, "MANIFEST.csv"))) if r["source_id"] == "D1"]
    assert len(rows) == 17
    assert all(r["md5_ok"] == "True" and r["parse_ok"] == "True" for r in rows)


def test_all_years_loaded(con):
    assert [y for (y,) in q(con, "SELECT DISTINCT file_year FROM d1 ORDER BY 1")] == list(range(2014, 2026))


def test_schema_quirks_pinned(con):
    s = dict(q(con, "SELECT year, columns FROM d1_schema"))
    assert "sum" in s[2023].split("|") and "customers_out" not in s[2023].split("|")
    assert "total_customers" in s[2024].split("|")
    base = "fips_code|county|state|customers_out|run_start_time"
    assert all(s[y] == base for y in range(2014, 2023)), "unexpected schema change 2014-2022"


def test_fips_are_five_digits(con):
    assert q(con, "SELECT count(*) FROM d1 WHERE NOT regexp_matches(fips, '^[0-9]{5}$')")[0][0] == 0


def test_timestamps_parse_and_on_15min_grid(con):
    bad, off = q(con, "SELECT sum((ts IS NULL)::INT), sum((minute(ts) % 15 <> 0 OR second(ts) <> 0)::INT) FROM d1")[0]
    assert bad == 0 and off == 0


def test_no_negative_values(con):
    assert q(con, "SELECT count(*) FROM d1 WHERE cust < 0")[0][0] == 0


def test_blank_values_only_in_known_years(con):
    years = {y for (y,) in q(con, "SELECT DISTINCT file_year FROM d1 WHERE cust_raw IS NULL OR trim(cust_raw) = ''")}
    assert years <= {2020}, f"blank customers_out appeared in new years: {years}"


def test_no_unparsable_values(con):
    assert q(con, "SELECT count(*) FROM d1 WHERE cust IS NULL AND NOT (cust_raw IS NULL OR trim(cust_raw) = '')")[0][0] == 0


def test_rows_stay_in_file_year(con):
    assert q(con, "SELECT count(*) FROM d1 WHERE year(ts) <> file_year")[0][0] == 0
