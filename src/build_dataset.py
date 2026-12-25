"""Build the daily analysis table from the data sources.

Inputs (kept out of the public repo, see README "Data"):
  - daily_health.csv   daily Apple Health aggregates
  - gezi_log.xlsx/.csv personal outing log, one row per outing
Weather is downloaded from the Open-Meteo historical archive.
Term, break and exam dates come from data/academic_calendar.csv.

Usage:
  python src/build_dataset.py --health data/daily_health.csv \
      --outings data/gezi_log.xlsx --out data/daily_dataset.csv \
      --weather-cache data/weather_istanbul.csv --calendar data/academic_calendar.csv
"""
import argparse
import os
import re

import holidays
import pandas as pd
import requests

ISTANBUL = {"latitude": 41.01, "longitude": 28.98}
WEATHER_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "daylight_duration",
]

# Farther outing types win when a day has more than one outing.
OUTING_RANK = {
    "none": 0,
    "kampus_ici_yakini": 1,
    "sehir_ici_gezi": 2,
    "sehir_disi_gezi": 3,
    "yurt_disi_gezi": 4,
}
# Phones were collected at school, so lesson-hour steps are missing on school
# days up to this date. See "Data cleaning" in the README.
PHONE_COLLECTED_UNTIL = pd.Timestamp("2023-12-04")

LABEL_FIXES = {"sehir_disi_ada": "sehir_disi_gezi", "yurt_disi": "yurt_disi_gezi"}


def parse_hours(text):
    """'13-19' -> (13, 19). Returns (None, None) when it cannot be read."""
    if pd.isna(text):
        return None, None
    m = re.fullmatch(r"\s*(\d{1,2})\s*-\s*(\d{1,2})\s*(am|pm)?\s*", str(text).lower())
    if not m:
        return None, None
    start, end = int(m.group(1)), int(m.group(2))
    if not (0 <= start <= 24 and 0 <= end <= 24 and start < end):
        return None, None
    return start, end


def hours_union(intervals):
    """Total hours covered by a list of (start, end) intervals."""
    hours = set()
    for start, end in intervals:
        hours.update(range(start, end))
    return len(hours)


def load_outings(path):
    if str(path).endswith((".xlsx", ".xls")):
        log = pd.read_excel(path)
    else:
        log = pd.read_csv(path)
    log["tarih"] = pd.to_datetime(log["tarih"]).dt.normalize()
    log["hareket_turu"] = log["hareket_turu"].str.strip().replace(LABEL_FIXES)
    unknown = set(log["hareket_turu"]) - set(OUTING_RANK)
    if unknown:
        raise ValueError(f"Unknown hareket_turu values: {unknown}")
    log[["start", "end"]] = log["saat_araligi"].apply(lambda s: pd.Series(parse_hours(s)))
    bad = log[log["start"].isna()]
    if len(bad):
        print("Unreadable saat_araligi (hours ignored):")
        print(bad[["tarih", "saat_araligi", "not"]].to_string(index=False))
    return log


def outings_per_day(log):
    rows = []
    for day, g in log.groupby("tarih"):
        main = max(g["hareket_turu"], key=OUTING_RANK.get)
        intervals = [(int(s), int(e)) for s, e in zip(g["start"], g["end"]) if pd.notna(s)]
        rows.append(
            {
                "date": day,
                "outing_type": main,
                "n_outings": len(g),
                "hours_out": hours_union(intervals) if intervals else None,
                "out_start_hour": min(s for s, _ in intervals) if intervals else None,
                "out_end_hour": max(e for _, e in intervals) if intervals else None,
            }
        )
    return pd.DataFrame(rows)


def place(note):
    """First word of the note, used as the trip destination ('Muğla 2. gün' -> 'muğla')."""
    return str(note).strip().split()[0].lower() if pd.notna(note) and str(note).strip() else ""


def trip_gap_days(log, max_gap=4):
    """Unlogged days between two trip days to the same place, close together.

    The log only lists days I remember clearly, so the middle days of a trip
    are sometimes missing. Those days are probably also travel days, so they
    should not be counted as normal days.
    """
    trips = log[log["hareket_turu"].isin(["sehir_disi_gezi", "yurt_disi_gezi"])].sort_values("tarih")
    trips = list(zip(trips["tarih"], trips["not"].map(place)))
    logged = set(log["tarih"])
    gaps = set()
    for (a, place_a), (b, place_b) in zip(trips, trips[1:]):
        if place_a == place_b and 1 < (b - a).days <= max_gap:
            gaps.update(d for d in pd.date_range(a, b)[1:-1] if d not in logged)
    return gaps


def fetch_weather(start, end):
    params = {
        **ISTANBUL,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(WEATHER_VARS),
        "timezone": "Europe/Istanbul",
    }
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=60)
    r.raise_for_status()
    w = pd.DataFrame(r.json()["daily"]).rename(
        columns={
            "time": "date",
            "temperature_2m_max": "temp_max_c",
            "temperature_2m_min": "temp_min_c",
            "temperature_2m_mean": "temp_mean_c",
            "precipitation_sum": "precip_mm",
            "daylight_duration": "daylight_h",
        }
    )
    w["date"] = pd.to_datetime(w["date"])
    w["daylight_h"] = (w["daylight_h"] / 3600).round(2)
    return w


def load_weather(start, end, cache_path=None):
    """Download weather once and reuse the saved copy (the API rate-limits)."""
    if cache_path and os.path.exists(cache_path):
        w = pd.read_csv(cache_path, parse_dates=["date"])
        if w["date"].min() <= start and w["date"].max() >= end:
            return w
    w = fetch_weather(start.date().isoformat(), end.date().isoformat())
    if cache_path:
        w.to_csv(cache_path, index=False, date_format="%Y-%m-%d")
    return w


def add_academic_period(df, calendar_path):
    """Label every day with a life stage and an academic period."""
    cal = pd.read_csv(calendar_path, parse_dates=["start", "end"]).sort_values("start")
    if (cal["end"] < cal["start"]).any():
        raise ValueError("Academic calendar has a period that ends before it starts")
    if (cal["start"].iloc[1:].values != (cal["end"].iloc[:-1] + pd.Timedelta(days=1)).values).any():
        raise ValueError("Academic calendar periods must follow each other without gaps or overlaps")
    if df["date"].min() < cal["start"].min() or df["date"].max() > cal["end"].max():
        raise ValueError("Academic calendar does not cover every day in the data")
    return pd.merge_asof(
        df.sort_values("date"),
        cal[["start", "life_stage", "academic_period"]],
        left_on="date",
        right_on="start",
    ).drop(columns="start")


def build(health_path, outings_path, weather_cache=None, calendar_path="data/academic_calendar.csv"):
    health = pd.read_csv(health_path, parse_dates=["date"])
    start, end = health["date"].min(), health["date"].max()

    weather = load_weather(start, end, weather_cache)
    log = load_outings(outings_path)
    outings = outings_per_day(log)

    df = health.merge(weather, on="date", how="left").merge(outings, on="date", how="left")
    df["outing_type"] = df["outing_type"].fillna("none")
    df["n_outings"] = df["n_outings"].fillna(0).astype(int)
    df["is_outing"] = df["outing_type"].ne("none")
    df["trip_gap"] = df["date"].isin(trip_gap_days(log))

    # Istanbul weather says nothing about days spent abroad.
    abroad = df["outing_type"].eq("yurt_disi_gezi")
    df.loc[abroad, ["temp_max_c", "temp_min_c", "temp_mean_c", "precip_mm", "daylight_h"]] = None

    tr = holidays.Turkey(years=range(start.year, end.year + 1))
    df["weekday"] = df["date"].dt.day_name()
    df["day_type"] = df["date"].dt.dayofweek.map(lambda d: "weekend" if d >= 5 else "weekday")
    df["public_holiday"] = df["date"].dt.date.map(lambda d: d in tr)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df = add_academic_period(df, calendar_path)

    # Flag the days whose step count misses the lesson hours.
    df["phone_collected"] = (
        (df["date"] <= PHONE_COLLECTED_UNTIL)
        & df["academic_period"].eq("term")
        & df["day_type"].eq("weekday")
        & ~df["public_holiday"]
    )
    return df


def check(df):
    """Stop if the table breaks a rule the analysis relies on."""
    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates")
    if (df["date"].diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError("Missing dates")
    if df[["steps", "distance_km", "life_stage", "academic_period"]].isna().any().any():
        raise ValueError("Missing values in a required column")
    if (df[["steps", "distance_km", "floors"]] < 0).any().any():
        raise ValueError("Negative activity values")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--health", required=True)
    p.add_argument("--outings", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--weather-cache", default="data/weather_istanbul.csv")
    p.add_argument("--calendar", default="data/academic_calendar.csv")
    a = p.parse_args()
    df = build(a.health, a.outings, a.weather_cache, a.calendar)
    check(df)
    df.to_csv(a.out, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {len(df)} days to {a.out}")
    print(df["outing_type"].value_counts().to_string())
    print(df.groupby(["life_stage", "academic_period"], sort=False).size().to_string())
    print(f"School days with the phone collected: {df['phone_collected'].sum()}")


if __name__ == "__main__":
    main()
