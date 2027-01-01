"""Shared helpers for the v2 pipeline: config, county scope, county time zones, local-day mapping, metrics file."""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))           # the code/ folder
sys.path.insert(0, os.path.join(CODE, "quality"))
from geo import nws_counties  # noqa: E402  (v1 helper, reads the D45 dbf without GIS libraries)

# NWS county time-zone letters (D45) -> IANA zone. Same table as v1 S06, but IANA zones follow daylight saving time.
TZ_LETTER = {"E": "America/New_York", "C": "America/Chicago", "M": "America/Denver", "m": "America/Phoenix",
             "P": "America/Los_Angeles", "A": "America/Anchorage", "H": "Pacific/Honolulu", "h": "America/Adak",
             "V": "America/Puerto_Rico", "G": "Pacific/Guam", "J": "Pacific/Guam", "K": "Pacific/Pago_Pago",
             "S": "Pacific/Pago_Pago", "e": "America/New_York", "c": "America/Chicago"}
# Arizona does not observe DST (state law), except the Navajo Nation. D45 marks three AZ counties "Mm" (split).
# Whole counties are used, so every Arizona county takes America/Phoenix (D-020).
STATE_ZONE_OVERRIDE = {"04": "America/Phoenix"}


def load_config(path: str | None = None) -> dict:
    path = path or os.path.join(CODE, "v2", "config.yaml")
    with open(path) as fh:
        return yaml.safe_load(fh)


def county_zone_table(raw: str, d45: str = "c_16ap26.zip") -> list[dict]:
    """One row per county FIPS: fips, tzcode (raw D45 code), zone (IANA), rule (how the zone was picked)."""
    seen: dict[str, dict] = {}
    for r in nws_counties(raw, d45):
        f = (r.get("FIPS") or "").strip()
        code = (r.get("TIME_ZONE") or "").strip()
        if not f or f in seen:          # D45 can list a county more than once (split by CWA); first listing wins
            continue
        if f[:2] in STATE_ZONE_OVERRIDE:
            zone, rule = STATE_ZONE_OVERRIDE[f[:2]], "state_override"
        elif code[:1] in TZ_LETTER:
            zone, rule = TZ_LETTER[code[:1]], ("first_letter_of_split" if len(code) > 1 else "letter")
        else:
            zone, rule = None, "unknown_code"
        seen[f] = {"fips": f, "tzcode": code, "zone": zone, "rule": rule}
    return [seen[k] for k in sorted(seen)]


def read_mcc(raw: str) -> dict[str, float]:
    """EAGLE-I modeled customers per county (MCC.csv; fixed 2022 vintage, L1)."""
    with open(os.path.join(raw, "D1", "MCC.csv"), newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    cols = list(rows[0].keys())
    fc = next(c for c in cols if "fips" in c.lower() or "county" in c.lower())
    cc = next(c for c in cols if "customer" in c.lower())
    out = {}
    for r in rows:
        f = (r[fc] or "").strip()
        if f.isdigit():
            try:
                out[f.zfill(5)] = float(r[cc])
            except ValueError:
                pass
    return out


def scope_counties(cfg: dict, mcc: dict[str, float], zones: list[dict]) -> tuple[list[str], list[dict]]:
    """In-scope county list (sorted) and a table of every excluded county with the reason."""
    zmap = {z["fips"]: z for z in zones}
    sc = cfg["scope"]
    keep, dropped = [], []
    for f in sorted(mcc):
        st = f[:2]
        if st not in sc["state_fips"]:
            reason = "not_50_states_dc"
        elif st in sc["exclude_states"]:
            reason = "excluded_state"
        elif f in sc["exclude_counties"]:
            reason = "excluded_county"
        elif not (mcc[f] > 0):
            reason = "mcc_not_positive"
        elif f not in zmap or zmap[f]["zone"] is None:
            reason = "no_time_zone"
        else:
            keep.append(f)
            continue
        dropped.append({"fips": f, "mcc": mcc[f], "reason": reason})
    return keep, dropped


def local_day_table(ts_list, zone_names) -> list[tuple]:
    """(ts_utc_naive, zone, local_date) for every UTC slot start and zone. Slots are tiny tables (~35k x ~10),
    so this is done in Python with zoneinfo and joined by both engines (same mapping for DuckDB and polars)."""
    out = []
    tzs = {z: ZoneInfo(z) for z in zone_names}
    for ts in ts_list:
        aware = ts.replace(tzinfo=timezone.utc)
        for z, tz in tzs.items():
            out.append((ts, z, aware.astimezone(tz).date()))
    return out


def slots_in_local_day(day, zone: str, minutes: int = 15) -> int:
    """Number of 15-minute slots in a local calendar day (92 or 100 on DST change days, else 96)."""
    tz = ZoneInfo(zone)
    a = datetime(day.year, day.month, day.day, tzinfo=tz)
    nxt = day + timedelta(days=1)
    b = datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz)
    return int((b.astimezone(timezone.utc) - a.astimezone(timezone.utc)).total_seconds() // (60 * minutes))


def update_metrics(path: str, part: dict) -> dict:
    """Deep-merge `part` into the metrics JSON at `path` (created if missing)."""
    m = json.load(open(path)) if os.path.exists(path) else {}

    def merge(a, b):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                merge(a[k], v)
            else:
                a[k] = v
    merge(m, part)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(m, fh, indent=1, sort_keys=True, default=str)
    return m
