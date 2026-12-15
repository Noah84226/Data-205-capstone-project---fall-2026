# -*- coding: utf-8 -*-
"""DATA 205 final project: Montgomery County MC311 Service Requests and Crime.
Noah Mengesha
This script uses only the two specified Montgomery County datasets:
  * MC311ServiceRequests-API, Socrata view jrcn-in39
  * Crime, Socrata dataset icn6-v9z3

The analysis window is January 1, 2017 through December 31, 2025.
The script downloads current public records, logs the extraction time, cleans
and analyzes the records, and exports tables and figures. Because the county
sources are updated, a new run can differ from the November 17, 2026 snapshot
reported in the submitted report and presentation.

For ZIP-code population adjustment, a Census API key is required by the
Census Bureau's current API service. Set CENSUS_API_KEY in the environment or
pass --census-api-key. If no key is supplied, the non-population analyses still
run and the population-adjusted model is skipped with a clear message.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from scipy import stats
from scipy.stats import chi2_contingency, kruskal, spearmanr
import statsmodels.api as sm
import statsmodels.formula.api as smf

# -----------------------------------------------------------------------------
# 1. Project configuration
# -----------------------------------------------------------------------------

BASE_URL = "https://data.montgomerycountymd.gov"
MC311_DATASET_ID = "jrcn-in39"
CRIME_DATASET_ID = "icn6-v9z3"
START_DATE = "2017-01-01"
END_DATE_EXCLUSIVE = "2026-01-01"
START_TIMESTAMP = "2017-01-01T00:00:00"
END_TIMESTAMP = "2026-01-01T00:00:00"
PAGE_SIZE = 50000
RANDOM_SEED = 42
MODEL_SAMPLE_SIZE = 300000
SURVIVAL_SAMPLE_SIZE = 300000
TOP_DEPARTMENTS_FOR_SURVIVAL = 7

# The following values are the rounded reference values reported from the
# November 17, 2026 progress-report snapshot. They are comparison targets only;
# they are not used to overwrite or manufacture results from refreshed data.
REPORT_SNAPSHOT = {
    "snapshot_date": "2026-11-17",
    "mc311_annual_thousands": {
        2017: 559.0, 2018: 546.8, 2019: 554.9, 2020: 576.1, 2021: 584.5,
        2022: 565.2, 2023: 535.0, 2024: 535.4, 2025: 531.1,
    },
    "crime_incidents_annual_thousands": {
        2017: 51.8, 2018: 49.8, 2019: 48.4, 2020: 41.4, 2021: 41.5,
        2022: 45.0, 2023: 43.4, 2024: 46.2, 2025: 44.3,
    },
    "department_share_percent": {
        "DEP": 31.7, "DOT": 13.3, "HHS": 10.9, "DPS": 10.7,
        "Non-MCG": 8.1, "FIN": 7.7, "DHCA": 6.3, "POL": 2.9,
    },
    "closure_distribution_percent": {
        "Same day": 68.2, "1 day": 6.1, "2-7 days": 15.2,
        "8-30 days": 7.6, "31-365 days": 1.8, "Over 1 year": 1.1,
    },
    "sla_on_time_overall_percent": 86.0,
    "kruskal_wallis_H": 1480000.0,
    "kruskal_epsilon_squared": 0.30,
    "sla_chi_square": 94806.0,
    "sla_cramers_v": 0.19,
    "sla_on_time_by_department_percent": {
        "FIN": 98.0, "HHS": 91.2, "DPS": 89.9, "OHR": 86.2,
        "DHCA": 85.9, "DEP": 85.2, "DOT": 72.1,
    },
    "property_offense_share_percent": 49.0,
    "zip_spearman_rho": 0.76,
    "zip_spearman_n": 38,
    "monthly_raw_rho": 0.08,
    "monthly_raw_p": 0.39,
    "monthly_residual_rho": -0.10,
    "monthly_residual_p": 0.28,
    "monthly_change_rho": 0.32,
}

MC311_REQUIRED_FIELDS = [
    "sr_num", "created", "closed", "sr_stat_id", "department",
    "sr_area", "sr_sub_area", "faq_ques_text", "x_sla",
    "sr_subtype_cd", "x_city", "x_zipcode",
]
MC311_OPTIONAL_FIELDS = ["x_councildist"]

CRIME_REQUIRED_FIELDS = [
    "incident_id", "start_date", "crimename1", "crimename2",
    "district", "zip_code", "victims",
]
CRIME_OPTIONAL_FIELDS = ["latitude", "longitude", "crimename3"]

SLA_DEPARTMENTS = ["FIN", "HHS", "DPS", "OHR", "DHCA", "DEP", "DOT"]


def make_session() -> requests.Session:
    """Create a retry-enabled HTTP session for Socrata and Census requests."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "DATA205-Montgomery-County-Analysis/1.0"})
    app_token = os.getenv("SOCRATA_APP_TOKEN", "").strip()
    if app_token:
        session.headers.update({"X-App-Token": app_token})
    return session


SESSION = make_session()


def get_socrata_metadata(dataset_id: str) -> dict:
    """Read official Socrata metadata and return its JSON object."""
    url = f"{BASE_URL}/api/views/{dataset_id}.json"
    response = SESSION.get(url, timeout=60)
    response.raise_for_status()
    return response.json()


def get_api_fields(metadata: dict) -> set:
    """Return API field names advertised by the Socrata metadata."""
    fields = set()
    for column in metadata.get("columns", []):
        field_name = column.get("fieldName")
        if field_name:
            fields.add(field_name)
    return fields


def socrata_count(dataset_id: str, where_clause: str) -> int:
    """Get the exact number of records matching a SoQL WHERE clause."""
    url = f"{BASE_URL}/resource/{dataset_id}.json"
    params = {"$select": "count(*) AS total_rows", "$where": where_clause}
    response = SESSION.get(url, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    if not payload:
        return 0
    return int(payload[0].get("total_rows", 0))


def fetch_socrata_dataset(
    dataset_id: str,
    date_field: str,
    required_fields: Sequence[str],
    optional_fields: Sequence[str],
    order_fields: Sequence[str],
    cache_dir: Path,
    refresh: bool = False,
    page_size: int = PAGE_SIZE,
) -> pd.DataFrame:
    """Download a date-filtered Socrata dataset in resumable yearly Parquet pages.

    The metadata endpoint is checked first so that the notebook fails clearly
    if the specified view's field names change. Optional fields are included
    only when the official metadata advertises them. Downloading one calendar
    year at a time keeps each page offset manageable for multi-million-row data.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    combined_path = cache_dir / f"{dataset_id}_{START_DATE}_{END_DATE_EXCLUSIVE}.parquet"
    parts_dir = cache_dir / f"{dataset_id}_parts"

    if combined_path.exists() and not refresh:
        print(f"Loading cached {dataset_id} data from {combined_path}")
        return pd.read_parquet(combined_path)

    metadata = get_socrata_metadata(dataset_id)
    available_fields = get_api_fields(metadata)
    missing = [field for field in required_fields if field not in available_fields]
    if missing:
        raise ValueError(
            f"The official view {dataset_id} does not expose expected fields: {missing}. "
            f"Available API fields include: {sorted(available_fields)[:50]}"
        )

    selected_fields = list(required_fields) + [
        field for field in optional_fields if field in available_fields
    ]
    selected_fields = list(dict.fromkeys(selected_fields))
    if refresh and parts_dir.exists():
        for old_part in parts_dir.glob("*.parquet"):
            old_part.unlink()
    parts_dir.mkdir(parents=True, exist_ok=True)

    url = f"{BASE_URL}/resource/{dataset_id}.json"
    order_clause = ", ".join(f"{field} ASC" for field in order_fields)
    expected_part_files = []
    total_rows = 0

    for year in range(2017, 2026):
        year_start = f"{year}-01-01T00:00:00"
        year_end = f"{year + 1}-01-01T00:00:00"
        where_clause = f"{date_field} >= '{year_start}' AND {date_field} < '{year_end}'"
        year_total = socrata_count(dataset_id, where_clause)
        total_rows += year_total
        page_count = math.ceil(year_total / page_size) if year_total else 0
        print(f"{dataset_id} {year}: {year_total:,} rows")

        for page_number in range(page_count):
            offset = page_number * page_size
            part_path = parts_dir / f"part_{year}_{page_number:05d}.parquet"
            expected_part_files.append(part_path)
            if part_path.exists() and not refresh:
                continue
            params = {
                "$select": ",".join(selected_fields),
                "$where": where_clause,
                "$order": order_clause,
                "$limit": page_size,
                "$offset": offset,
            }
            response = SESSION.get(url, params=params, timeout=180)
            response.raise_for_status()
            records = response.json()
            if not records:
                print(f"Warning: empty response for {dataset_id} {year} at offset {offset:,}.")
                break
            page = pd.DataFrame.from_records(records)
            page.to_parquet(part_path, index=False)
            print(f"  page {page_number + 1}/{page_count}: {len(page):,} rows")
            time.sleep(0.05)

    if total_rows == 0:
        raise RuntimeError(f"No records were returned for {dataset_id} in the requested study period.")
    part_files = [path for path in expected_part_files if path.exists()]
    if not part_files:
        raise RuntimeError(f"No cached data pages were created for {dataset_id}.")

    frames = [pd.read_parquet(part) for part in part_files]
    data = pd.concat(frames, ignore_index=True)
    if len(data) != total_rows:
        print(
            f"Warning: Socrata count reported {total_rows:,} rows for {dataset_id}, "
            f"but downloaded pages contain {len(data):,}. The source may have changed during extraction."
        )
    data.to_parquet(combined_path, index=False)
    print(f"Saved {len(data):,} rows to {combined_path}")
    return data


def clean_text(series: pd.Series) -> pd.Series:
    """Strip HTML tags and normalize whitespace in text fields."""
    values = series.astype("string").fillna("")
    values = values.map(lambda value: html.unescape(str(value)))
    values = values.str.replace(r"<[^>]*>", " ", regex=True)
    values = values.str.replace(r"\s+", " ", regex=True).str.strip()
    return values.replace("", pd.NA)


def standardize_zip(series: pd.Series) -> pd.Series:
    """Return five-character ZIP strings without converting ZIPs to numbers."""
    text = series.astype("string").str.strip()
    extracted = text.str.extract(r"(\d{5})", expand=False)
    return extracted.astype("string").str.zfill(5)


def clean_mc311(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean MC311 requests and derive resolution/SLA variables."""
    df = raw.copy()
    df["sr_num"] = df["sr_num"].astype("string").str.strip()
    df = df.drop_duplicates(subset=["sr_num"], keep="first").copy()

    df["created"] = pd.to_datetime(df["created"], errors="coerce")
    df["closed"] = pd.to_datetime(df["closed"], errors="coerce")
    df = df[df["created"].notna()].copy()
    df = df[(df["created"] >= START_DATE) & (df["created"] < END_DATE_EXCLUSIVE)].copy()

    text_columns = [
        "sr_stat_id", "department", "sr_area", "sr_sub_area",
        "faq_ques_text", "sr_subtype_cd", "x_city",
    ]
    for column in text_columns:
        if column in df.columns:
            df[column] = clean_text(df[column])

    for column in ["sr_area", "sr_sub_area"]:
        df[column] = df[column].fillna("Unassigned")

    df["x_sla"] = pd.to_numeric(df["x_sla"], errors="coerce")
    df["zip_code"] = standardize_zip(df["x_zipcode"])
    df["year"] = df["created"].dt.year.astype("Int64")
    df["month"] = df["created"].dt.month.astype("Int64")
    df["year_month"] = df["created"].dt.to_period("M").astype("string")
    elapsed = df["closed"] - df["created"]
    df["resolution_days_exact"] = elapsed.dt.total_seconds() / 86400.0
    # The report's resolution-time groups are expressed in whole elapsed days.
    # Timedelta.dt.days preserves that whole-day convention (floor of duration).
    df["resolution_days"] = elapsed.dt.days.astype("float")
    invalid_duration = df["resolution_days_exact"] < 0
    df.loc[invalid_duration, ["resolution_days", "resolution_days_exact"]] = np.nan
    df["is_closed"] = df["closed"].notna() & df["resolution_days"].notna()
    df["field_service"] = df["x_sla"].ge(2).fillna(False)
    df["on_time"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    on_time_mask = df["field_service"] & df["is_closed"] & df["x_sla"].notna()
    df.loc[on_time_mask, "on_time"] = (
        df.loc[on_time_mask, "resolution_days"] <= df.loc[on_time_mask, "x_sla"]
    )
    return df.reset_index(drop=True)


def clean_crime(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean offense rows and return both offense-level and incident-level data."""
    df = raw.copy()
    df["incident_id"] = df["incident_id"].astype("string").str.strip()
    df["start_datetime"] = pd.to_datetime(df["start_date"], errors="coerce")
    df = df[df["start_datetime"].notna()].copy()
    df = df[
        (df["start_datetime"] >= START_DATE)
        & (df["start_datetime"] < END_DATE_EXCLUSIVE)
    ].copy()

    for column in ["crimename1", "crimename2", "district"]:
        df[column] = clean_text(df[column])
    df["zip_code"] = standardize_zip(df["zip_code"])
    df["victims"] = pd.to_numeric(df["victims"], errors="coerce")
    df["year"] = df["start_datetime"].dt.year.astype("Int64")
    df["month"] = df["start_datetime"].dt.month.astype("Int64")
    df["year_month"] = df["start_datetime"].dt.to_period("M").astype("string")

    # Offense rows are kept for category summaries. Incident trends require an ID.
    incidents = (
        df[df["incident_id"].notna() & df["incident_id"].ne("")]
        .sort_values("start_datetime")
        .drop_duplicates(subset=["incident_id"], keep="first")
        .copy()
    )
    return df.reset_index(drop=True), incidents.reset_index(drop=True)


def make_closure_distribution(mc311: pd.DataFrame) -> pd.DataFrame:
    """Create mutually exclusive closure-time groups matching the report labels."""
    closed = mc311.loc[mc311["is_closed"] & mc311["resolution_days"].notna()].copy()
    d = closed["resolution_days"]
    labels = np.select(
        [d < 1, d < 2, d < 8, d < 31, d < 366],
        ["Same day", "1 day", "2-7 days", "8-30 days", "31-365 days"],
        default="Over 1 year",
    )
    closed["resolution_group"] = labels
    order = ["Same day", "1 day", "2-7 days", "8-30 days", "31-365 days", "Over 1 year"]
    out = closed["resolution_group"].value_counts().reindex(order, fill_value=0).rename_axis("resolution_group").reset_index(name="requests")
    out["percent"] = out["requests"] / out["requests"].sum() * 100
    return out


def make_annual_tables(mc311: pd.DataFrame, crime_incidents: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    mc_annual = mc311.groupby("year", dropna=True).size().rename("mc311_requests").reset_index()
    crime_annual = crime_incidents.groupby("year", dropna=True).size().rename("crime_incidents").reset_index()
    years = pd.DataFrame({"year": list(range(2017, 2026))})
    annual = years.merge(mc_annual, on="year", how="left").merge(crime_annual, on="year", how="left")
    annual[["mc311_requests", "crime_incidents"]] = annual[["mc311_requests", "crime_incidents"]].fillna(0).astype(int)
    return annual, mc_annual


def make_department_tables(mc311: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    department = (
        mc311.groupby("department", dropna=False).size()
        .rename("requests").reset_index()
        .sort_values("requests", ascending=False)
    )
    department["share_percent"] = department["requests"] / department["requests"].sum() * 100
    without_dep = mc311.loc[mc311["department"].ne("DEP")]
    department_without_dep = (
        without_dep.groupby("department", dropna=False).size()
        .rename("requests").reset_index()
        .sort_values("requests", ascending=False)
    )
    if not department_without_dep.empty:
        department_without_dep["share_percent_without_DEP"] = (
            department_without_dep["requests"] / department_without_dep["requests"].sum() * 100
        )
    request_type = (
        mc311.groupby("faq_ques_text", dropna=False).size()
        .rename("requests").reset_index()
        .sort_values("requests", ascending=False)
    )
    request_type["request_type"] = request_type["faq_ques_text"].fillna("Unassigned")
    return department, department_without_dep, request_type[["request_type", "requests"]]


def make_sla_tables(mc311: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    field_closed = mc311.loc[
        mc311["field_service"] & mc311["is_closed"] & mc311["on_time"].notna(),
        ["department", "year", "on_time"],
    ].copy()
    resolution_data = mc311.loc[
        mc311["is_closed"] & mc311["resolution_days"].notna(),
        ["department", "year", "resolution_days"],
    ].copy()
    if field_closed.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {
            "overall_on_time_percent": np.nan, "n_field_service_closed": 0
        }

    sla_by_department = (
        field_closed.groupby("department")
        .agg(requests=("on_time", "size"), on_time_count=("on_time", "sum"))
        .reset_index()
    )
    sla_by_department["on_time_percent"] = sla_by_department["on_time_count"] / sla_by_department["requests"] * 100

    sla_by_department_year = (
        field_closed.groupby(["department", "year"])
        .agg(requests=("on_time", "size"), on_time_count=("on_time", "sum"))
        .reset_index()
    )
    sla_by_department_year["on_time_percent"] = (
        sla_by_department_year["on_time_count"] / sla_by_department_year["requests"] * 100
    )

    resolution_by_department = (
        resolution_data.groupby("department")["resolution_days"]
        .agg(requests="count", mean_days="mean", median_days="median", std_days="std")
        .reset_index()
        .sort_values("median_days")
    )
    summary = {
        "overall_on_time_percent": float(field_closed["on_time"].astype(bool).mean() * 100),
        "n_field_service_closed": int(len(field_closed)),
    }
    return (
        sla_by_department.sort_values("on_time_percent", ascending=False),
        sla_by_department_year.sort_values(["department", "year"]),
        resolution_by_department,
        summary,
    )


def make_zip_table(mc311: pd.DataFrame, crime_incidents: pd.DataFrame) -> pd.DataFrame:
    mc_zip = (
        mc311.loc[mc311["zip_code"].notna()]
        .groupby("zip_code").size().rename("mc311_requests").reset_index()
    )
    crime_zip = (
        crime_incidents.loc[crime_incidents["zip_code"].notna()]
        .groupby("zip_code").size().rename("crime_incidents").reset_index()
    )
    return mc_zip.merge(crime_zip, on="zip_code", how="inner").sort_values("zip_code").reset_index(drop=True)


def make_monthly_table(mc311: pd.DataFrame, crime_incidents: pd.DataFrame) -> pd.DataFrame:
    mc_month = mc311.groupby("year_month").size().rename("mc311_requests")
    crime_month = crime_incidents.groupby("year_month").size().rename("crime_incidents")
    periods = pd.period_range("2017-01", "2025-12", freq="M")
    frame = pd.DataFrame({"year_month": periods.astype(str)})
    frame = frame.merge(mc_month.reset_index(), on="year_month", how="left")
    frame = frame.merge(crime_month.reset_index(), on="year_month", how="left")
    frame[["mc311_requests", "crime_incidents"]] = frame[["mc311_requests", "crime_incidents"]].fillna(0).astype(int)
    dates = pd.PeriodIndex(frame["year_month"], freq="M")
    frame["year"] = dates.year
    frame["month"] = dates.month
    frame["mc311_change"] = frame["mc311_requests"].diff()
    frame["crime_change"] = frame["crime_incidents"].diff()
    return frame


def make_descriptive_statistics(
    mc311: pd.DataFrame,
    crime_offenses: pd.DataFrame,
    crime_incidents: pd.DataFrame,
    sla_summary: dict,
) -> pd.DataFrame:
    """Create descriptive statistics for the main analytical variables."""
    rows = []

    def add_stat(variable: str, statistic: str, value, unit: str = "") -> None:
        rows.append({"variable": variable, "statistic": statistic, "value": value, "unit": unit})

    add_stat("MC311 service requests", "count", int(len(mc311)), "requests")
    add_stat("MC311 request IDs", "unique", int(mc311["sr_num"].nunique()), "IDs")
    add_stat("MC311 open requests", "count", int((~mc311["is_closed"]).sum()), "requests")
    add_stat("MC311 records with ZIP", "percent", float(mc311["zip_code"].notna().mean() * 100), "%")
    add_stat("MC311 field-service requests (SLA >= 2 days)", "count", int(mc311["field_service"].sum()), "requests")
    add_stat("MC311 field-service on-time closure", "percent", sla_summary.get("overall_on_time_percent", np.nan), "%")
    add_stat("Crime offense rows", "count", int(len(crime_offenses)), "offense rows")
    add_stat("Distinct crime incidents", "count", int(crime_incidents["incident_id"].nunique()), "incidents")

    resolution = mc311.loc[mc311["is_closed"], "resolution_days"].dropna()
    for statistic, value in resolution.describe(percentiles=[0.25, 0.5, 0.75]).items():
        add_stat("MC311 resolution days", statistic, float(value), "days")
    sla = mc311.loc[mc311["field_service"], "x_sla"].dropna()
    for statistic, value in sla.describe(percentiles=[0.25, 0.5, 0.75]).items():
        add_stat("MC311 field-service SLA target", statistic, float(value), "days")
    victims = pd.to_numeric(crime_offenses["victims"], errors="coerce").dropna()
    for statistic, value in victims.describe(percentiles=[0.25, 0.5, 0.75]).items():
        add_stat("Crime victims per offense row", statistic, float(value), "victims")
    return pd.DataFrame(rows)


def make_cleaning_audit(mc_raw: pd.DataFrame, mc311: pd.DataFrame,
                        crime_raw: pd.DataFrame, crime_offenses: pd.DataFrame,
                        crime_incidents: pd.DataFrame) -> pd.DataFrame:
    """Record row counts and key cleaning checks for transparency."""
    rows = [
        {"dataset": "MC311", "check": "Rows returned by date-filtered API", "value": int(len(mc_raw))},
        {"dataset": "MC311", "check": "Rows after cleaning and request-ID de-duplication", "value": int(len(mc311))},
        {"dataset": "MC311", "check": "Duplicate request IDs removed", "value": int(len(mc_raw) - len(mc311))},
        {"dataset": "MC311", "check": "Unique request IDs after cleaning", "value": int(mc311["sr_num"].nunique())},
        {"dataset": "MC311", "check": "Missing creation timestamps after cleaning", "value": int(mc311["created"].isna().sum())},
        {"dataset": "MC311", "check": "Missing closure timestamps (treated as open)", "value": int(mc311["closed"].isna().sum())},
        {"dataset": "MC311", "check": "Missing ZIP codes", "value": int(mc311["zip_code"].isna().sum())},
        {"dataset": "Crime", "check": "Rows returned by date-filtered API", "value": int(len(crime_raw))},
        {"dataset": "Crime", "check": "Offense rows after date and field cleaning", "value": int(len(crime_offenses))},
        {"dataset": "Crime", "check": "Offense rows without Incident ID", "value": int(crime_offenses["incident_id"].isna().sum())},
        {"dataset": "Crime", "check": "Distinct Incident ID values", "value": int(crime_incidents["incident_id"].nunique())},
        {"dataset": "Crime", "check": "Offense rows missing ZIP", "value": int(crime_offenses["zip_code"].isna().sum())},
    ]
    return pd.DataFrame(rows)


def build_interpretation_text(annual: pd.DataFrame, department_table: pd.DataFrame,
                              closure_distribution: pd.DataFrame, sla_summary: dict,
                              tests: dict, metadata: dict) -> str:
    """Write plain-language interpretation based on the current live results."""
    annual_ix = annual.set_index("year")
    first_mc = float(annual_ix.loc[2017, "mc311_requests"])
    last_mc = float(annual_ix.loc[2025, "mc311_requests"])
    first_crime = float(annual_ix.loc[2017, "crime_incidents"])
    last_crime = float(annual_ix.loc[2025, "crime_incidents"])
    mc_change = ((last_mc / first_mc) - 1) * 100 if first_mc else np.nan
    crime_change = ((last_crime / first_crime) - 1) * 100 if first_crime else np.nan
    top_department = department_table.iloc[0] if not department_table.empty else None
    same_day = closure_distribution.loc[closure_distribution["resolution_group"] == "Same day", "percent"]
    same_day_pct = float(same_day.iloc[0]) if len(same_day) else np.nan
    monthly = tests.get("monthly_correlations", {})
    zip_test = tests.get("zip_spearman", {})

    lines = [
        "# Automatically generated interpretation",
        "",
        f"Data were extracted at {metadata['extraction_timestamp_utc']} (UTC) for January 1, 2017 through December 31, 2025.",
        "",
        f"MC311 request volume changed by {mc_change:.1f}% between 2017 and 2025, from {first_mc:,.0f} to {last_mc:,.0f} requests.",
        f"Distinct recorded crime incidents changed by {crime_change:.1f}% over the same period, from {first_crime:,.0f} to {last_crime:,.0f} incidents.",
    ]
    if top_department is not None:
        lines.append(f"The largest MC311 department in this run was {top_department['department']}, with {top_department['share_percent']:.1f}% of requests.")
    lines.append(f"The same-day/under-one-day closure group represented {same_day_pct:.1f}% of closed requests. The overall median is shown in descriptive_statistics.csv.")
    lines.append(f"Among closed field-service requests, {sla_summary.get('overall_on_time_percent', np.nan):.1f}% were recorded as closed within the SLA target.")
    if zip_test:
        lines.append(f"Across {zip_test['n']} ZIP codes, the raw MC311/crime Spearman correlation was {zip_test['rho']:.2f} (p={zip_test['p_value']:.3g}). This is an association between recorded totals, not evidence of causation; population size can influence both totals.")
    if monthly:
        lines.append(f"For 108 monthly observations, the raw correlation was {monthly['raw_rho']:.2f} (p={monthly['raw_p_value']:.3g}); after removing year and month-of-year effects, the residual correlation was {monthly['residual_rho']:.2f} (p={monthly['residual_p_value']:.3g}). Month-to-month changes correlated at {monthly['change_rho']:.2f} (p={monthly['change_p_value']:.3g}).")
    lines.extend([
        "",
        "Interpretation limits: administrative records represent reported and recorded activity, not every crime or every community need. MC311 ZIP information is incomplete. ZIP codes and Census ZCTAs are not identical, and a single 2024 ACS population estimate is not an annual population series for 2017-2025.",
        "",
        f"Snapshot note: the report and presentation use a November {REPORT_SNAPSHOT['snapshot_date']} snapshot. County datasets are refreshed, so live-run figures can differ. See report_snapshot_comparison.csv for the numeric comparison.",
    ])
    return "\n".join(lines)


def residualize_monthly(monthly: pd.DataFrame, value_column: str) -> pd.Series:
    """Remove year and month-of-year fixed effects from a monthly count series."""
    model_data = monthly[["year", "month", value_column]].copy()
    fit = smf.ols(f"{value_column} ~ C(year) + C(month)", data=model_data).fit()
    return pd.Series(fit.resid, index=monthly.index)


def run_descriptive_tests(
    mc311: pd.DataFrame,
    crime_incidents: pd.DataFrame,
    department_table: pd.DataFrame,
    sla_table: pd.DataFrame,
    zip_table: pd.DataFrame,
    monthly_table: pd.DataFrame,
) -> Tuple[pd.DataFrame, dict]:
    """Run Kruskal-Wallis, SLA chi-square, ZIP Spearman, and monthly correlations."""
    test_rows = []
    test_details = {}

    # M3: compare closed-request resolution-time distributions by department.
    duration_data = mc311.loc[
        mc311["field_service"] & mc311["is_closed"] & mc311["resolution_days"].notna()
    ]
    duration_groups = [
        group["resolution_days"].to_numpy()
        for _, group in duration_data.groupby("department")
        if len(group) >= 2
    ]
    if len(duration_groups) >= 2:
        kw = kruskal(*duration_groups, nan_policy="omit")
        n_total = int(sum(len(group) for group in duration_groups))
        k_groups = len(duration_groups)
        epsilon_squared = max(0.0, (float(kw.statistic) - k_groups + 1) / max(1, n_total - k_groups))
        test_details["kruskal_wallis"] = {
            "statistic_H": float(kw.statistic),
            "p_value": float(kw.pvalue),
            "epsilon_squared": float(epsilon_squared),
            "groups": int(k_groups),
            "n": int(n_total),
        }
        test_rows.append({"analysis": "Resolution days by department (Kruskal-Wallis)", "statistic": float(kw.statistic), "p_value": float(kw.pvalue), "effect_size": float(epsilon_squared), "effect_size_name": "epsilon-squared", "n": n_total})

    # M4: department association with on-time closure for the seven departments
    # shown in the report/presentation.
    field_closed = mc311.loc[
        mc311["field_service"] & mc311["is_closed"] & mc311["on_time"].notna()
        & mc311["department"].isin(SLA_DEPARTMENTS)
    ].copy()
    if not field_closed.empty:
        contingency = pd.crosstab(field_closed["department"], field_closed["on_time"].astype(bool))
        contingency = contingency.reindex(index=SLA_DEPARTMENTS, columns=[False, True], fill_value=0)
        contingency = contingency.loc[contingency.sum(axis=1) > 0]
        chi2, p_value, dof, expected = chi2_contingency(contingency)
        n = int(contingency.to_numpy().sum())
        denom = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
        cramers_v = math.sqrt(chi2 / (n * denom)) if n and denom > 0 else np.nan
        test_details["sla_chi_square"] = {
            "chi_square": float(chi2), "p_value": float(p_value), "degrees_freedom": int(dof),
            "cramers_v": float(cramers_v), "n": n,
            "departments": contingency.index.tolist(),
        }
        test_rows.append({"analysis": "On-time closure by department (chi-square)", "statistic": float(chi2), "p_value": float(p_value), "effect_size": float(cramers_v), "effect_size_name": "Cramer's V", "n": n})

    # L1: raw ZIP totals.
    if len(zip_table) >= 3:
        zip_rho, zip_p = spearmanr(zip_table["mc311_requests"], zip_table["crime_incidents"])
        test_details["zip_spearman"] = {"rho": float(zip_rho), "p_value": float(zip_p), "n": int(len(zip_table))}
        test_rows.append({"analysis": "MC311 requests vs crime incidents by ZIP (Spearman)", "statistic": float(zip_rho), "p_value": float(zip_p), "effect_size": float(zip_rho), "effect_size_name": "Spearman rho", "n": int(len(zip_table))})

    # L2: raw monthly counts, residuals after year/month effects, and changes.
    raw_rho, raw_p = spearmanr(monthly_table["mc311_requests"], monthly_table["crime_incidents"])
    monthly_table["mc311_residual"] = residualize_monthly(monthly_table, "mc311_requests")
    monthly_table["crime_residual"] = residualize_monthly(monthly_table, "crime_incidents")
    residual_rho, residual_p = spearmanr(monthly_table["mc311_residual"], monthly_table["crime_residual"])
    changes = monthly_table.dropna(subset=["mc311_change", "crime_change"])
    change_rho, change_p = spearmanr(changes["mc311_change"], changes["crime_change"])
    test_details["monthly_correlations"] = {
        "raw_rho": float(raw_rho), "raw_p_value": float(raw_p),
        "residual_rho": float(residual_rho), "residual_p_value": float(residual_p),
        "change_rho": float(change_rho), "change_p_value": float(change_p),
        "n_months": int(len(monthly_table)), "n_changes": int(len(changes)),
    }
    test_rows.extend([
        {"analysis": "Monthly raw counts (Spearman)", "statistic": float(raw_rho), "p_value": float(raw_p), "effect_size": float(raw_rho), "effect_size_name": "Spearman rho", "n": int(len(monthly_table))},
        {"analysis": "Monthly residual counts (Spearman)", "statistic": float(residual_rho), "p_value": float(residual_p), "effect_size": float(residual_rho), "effect_size_name": "Spearman rho", "n": int(len(monthly_table))},
        {"analysis": "Month-to-month changes (Spearman)", "statistic": float(change_rho), "p_value": float(change_p), "effect_size": float(change_rho), "effect_size_name": "Spearman rho", "n": int(len(changes))},
    ])
    return pd.DataFrame(test_rows), test_details


def fetch_acs_zcta_population(api_key: str) -> pd.DataFrame:
    """Download 2024 ACS 5-year B01003 total population for all ZCTAs."""
    if not api_key or not api_key.strip():
        raise ValueError("A Census API key is required for the ACS population download.")
    url = "https://api.census.gov/data/2024/acs/acs5"
    params = {
        "get": "NAME,B01003_001E",
        "for": "zip code tabulation area:*",
        "key": api_key.strip(),
    }
    response = SESSION.get(url, params=params, timeout=180)
    response.raise_for_status()
    payload = response.json()
    population = pd.DataFrame(payload[1:], columns=payload[0])
    geography_column = next(
        (column for column in population.columns if column.lower().startswith("zip code tabulation area")),
        None,
    )
    if geography_column is None:
        raise ValueError(f"Census response did not include a ZCTA geography column: {population.columns.tolist()}")
    population = population.rename(columns={geography_column: "zip_code", "B01003_001E": "population"})
    population["zip_code"] = population["zip_code"].astype("string").str.zfill(5)
    population["population"] = pd.to_numeric(population["population"], errors="coerce")
    population = population.dropna(subset=["population"])
    return population[["zip_code", "NAME", "population"]].drop_duplicates("zip_code")


def fit_negative_binomial(zip_table: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Fit the population-exposure negative binomial model described in the report."""
    model_data = zip_table.dropna(subset=["population", "crime_incidents", "mc311_requests"]).copy()
    model_data = model_data[model_data["population"] > 0].copy()
    model_data["mc311_per_1000"] = model_data["mc311_requests"] / model_data["population"] * 1000
    model_data["crime_per_1000"] = model_data["crime_incidents"] / model_data["population"] * 1000
    model_data["log_mc311_rate"] = np.log(model_data["mc311_per_1000"].clip(lower=1e-6))

    if len(model_data) < 5:
        raise ValueError("Too few ZIP/ZCTA matches to fit the negative binomial model.")

    x = sm.add_constant(model_data[["log_mc311_rate"]], has_constant="add")
    y = model_data["crime_incidents"].astype(float)
    fit_method = "discrete NegativeBinomial with population exposure"
    try:
        model = sm.NegativeBinomial(y, x, exposure=model_data["population"], loglike_method="nb2")
        fitted = model.fit(disp=False, maxiter=300)
        params = fitted.params
        conf = fitted.conf_int()
        pvalues = fitted.pvalues
        aic = float(fitted.aic)
    except Exception as exc:
        # Stable fallback if the small geographic sample prevents NB2 convergence.
        fit_method = f"GLM NegativeBinomial fallback (alpha=1.0); primary fit issue: {type(exc).__name__}"
        glm = sm.GLM(
            y,
            x,
            family=sm.families.NegativeBinomial(alpha=1.0),
            offset=np.log(model_data["population"]),
        )
        fitted = glm.fit()
        params = fitted.params
        conf = fitted.conf_int()
        pvalues = fitted.pvalues
        aic = float(fitted.aic)

    term_names = list(x.columns)
    param_values = np.asarray(params, dtype=float)
    if len(param_values) > len(term_names):
        term_names.extend(["alpha"] if len(param_values) == len(term_names) + 1 else [f"extra_parameter_{i+1}" for i in range(len(param_values) - len(term_names))])
    standard_errors = np.asarray(fitted.bse, dtype=float)
    pvalue_values = np.asarray(pvalues, dtype=float)
    conf_values = np.asarray(conf, dtype=float)
    # Discrete NegativeBinomial may return NumPy arrays, while GLM returns
    # pandas Series/DataFrames. Normalize both result shapes before exporting.
    if conf_values.ndim == 2 and conf_values.shape[0] >= len(term_names):
        lower_values = conf_values[:len(term_names), 0]
        upper_values = conf_values[:len(term_names), 1]
    else:
        lower_values = np.full(len(term_names), np.nan)
        upper_values = np.full(len(term_names), np.nan)
    coef = pd.DataFrame({
        "term": term_names[:len(param_values)],
        "coefficient": param_values,
        "standard_error": standard_errors,
        "p_value": pvalue_values,
        "ci_lower": lower_values[:len(param_values)],
        "ci_upper": upper_values[:len(param_values)],
    })
    summary = {"method": fit_method, "n_zip_zcta": int(len(model_data)), "aic": aic}
    return model_data, {"coefficients": coef, "summary": summary, "fitted_model": fitted}


def fit_survival_and_logistic_models(
    mc311: pd.DataFrame,
    extraction_as_of: pd.Timestamp,
    output_dir: Path,
) -> dict:
    """Fit sampled Kaplan-Meier and logistic models with fixed random seeds.

    The submitted report describes capped samples with fixed random seeds for
    computational reproducibility. These model samples are deterministic and
    their sizes are written to the output summary. Descriptive counts and tests
    remain based on the full filtered datasets.
    """
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_results = {}

    # Select a fixed-seed sample before deriving survival variables to avoid
    # duplicating the full multi-million-row MC311 table in Colab memory.
    field_indices = mc311.index[mc311["field_service"]]
    if len(field_indices) > SURVIVAL_SAMPLE_SIZE:
        sampled_indices = pd.Series(field_indices).sample(SURVIVAL_SAMPLE_SIZE, random_state=RANDOM_SEED).to_numpy()
    else:
        sampled_indices = field_indices.to_numpy()
    survival_sample = mc311.loc[sampled_indices, [
        "created", "closed", "resolution_days", "is_closed", "department"
    ]].copy()
    # A closed record with an invalid negative duration is not reclassified as
    # an open/censored request; invalid duration records are excluded.
    invalid_closed = survival_sample["closed"].notna() & ~survival_sample["is_closed"]
    survival_sample = survival_sample.loc[~invalid_closed].copy()
    survival_sample["event_observed"] = survival_sample["is_closed"].astype(int)
    open_mask = ~survival_sample["is_closed"]
    open_duration = (extraction_as_of - survival_sample.loc[open_mask, "created"]).dt.days.astype(float)
    survival_sample.loc[open_mask, "survival_days"] = open_duration
    survival_sample.loc[~open_mask, "survival_days"] = survival_sample.loc[~open_mask, "resolution_days"]
    survival_sample = survival_sample.dropna(subset=["survival_days", "department"])
    survival_sample = survival_sample[survival_sample["survival_days"] >= 0].copy()

    top_departments = (
        survival_sample["department"].value_counts().head(TOP_DEPARTMENTS_FOR_SURVIVAL).index.tolist()
    )
    survival_sample = survival_sample[survival_sample["department"].isin(top_departments)].copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    kmf = KaplanMeierFitter()
    for department in top_departments:
        group = survival_sample[survival_sample["department"] == department]
        if len(group) < 10:
            continue
        kmf.fit(
            durations=group["survival_days"],
            event_observed=group["event_observed"],
            label=str(department),
        )
        kmf.plot_survival_function(ax=ax, ci_show=False)
    ax.set_title("Kaplan-Meier time to closure by department (fixed-seed sample)")
    ax.set_xlabel("Days since request creation")
    ax.set_ylabel("Probability request remains open")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "kaplan_meier_by_department.png", dpi=180)
    plt.close(fig)

    logrank_summary = None
    if survival_sample["department"].nunique() >= 2:
        logrank = multivariate_logrank_test(
            survival_sample["survival_days"],
            survival_sample["department"],
            survival_sample["event_observed"],
        )
        logrank_summary = {
            "test_statistic": float(logrank.test_statistic),
            "p_value": float(logrank.p_value),
            "n_sample": int(len(survival_sample)),
            "departments": top_departments,
        }
    model_results["kaplan_meier"] = logrank_summary

    # M4 logistic regression is fitted to closed field-service requests because
    # an on-time outcome cannot be assigned to a request that remains open.
    logistic_mask = mc311["field_service"] & mc311["is_closed"] & mc311["on_time"].notna()
    logistic_data = mc311.loc[logistic_mask, [
        "on_time", "department", "year", "month", "sr_subtype_cd"
    ]].copy()
    logistic_data = logistic_data.dropna(subset=["department", "year", "month", "sr_subtype_cd"])
    if len(logistic_data) > MODEL_SAMPLE_SIZE:
        logistic_data = logistic_data.sample(MODEL_SAMPLE_SIZE, random_state=RANDOM_SEED)
    logistic_data["on_time_binary"] = logistic_data["on_time"].astype(int)
    logistic_data["year"] = logistic_data["year"].astype(str)
    logistic_data["month"] = logistic_data["month"].astype(str)
    logistic_data["channel"] = logistic_data["sr_subtype_cd"].astype(str)

    logistic_formula = "on_time_binary ~ C(department) + C(year) + C(channel) + C(month)"
    logistic_fit = smf.glm(
        formula=logistic_formula,
        data=logistic_data,
        family=sm.families.Binomial(),
    ).fit()
    confidence = logistic_fit.conf_int()
    logistic_coefficients = pd.DataFrame({
        "term": logistic_fit.params.index,
        "coefficient": logistic_fit.params.values,
        "odds_ratio": np.exp(logistic_fit.params.values),
        "p_value": logistic_fit.pvalues.values,
        "or_ci_lower": np.exp(confidence.iloc[:, 0].values),
        "or_ci_upper": np.exp(confidence.iloc[:, 1].values),
    })
    logistic_coefficients.to_csv(output_dir / "logistic_regression_coefficients.csv", index=False)
    model_results["logistic_regression"] = {
        "formula": logistic_formula,
        "n_sample": int(len(logistic_data)),
        "sample_on_time_percent": float(logistic_data["on_time_binary"].mean() * 100),
        "deviance": float(logistic_fit.deviance),
        "aic": float(logistic_fit.aic),
        "coefficients_file": "logistic_regression_coefficients.csv",
    }
    return model_results


def create_figures(
    annual: pd.DataFrame,
    department_table: pd.DataFrame,
    closure_distribution: pd.DataFrame,
    sla_table: pd.DataFrame,
    monthly_table: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create project figures from the refreshed data."""
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(annual["year"], annual["mc311_requests"] / 1000, marker="o")
    ax.set_title("MC311 service requests by year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Requests (thousands)")
    ax.set_xticks(annual["year"])
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "mc311_annual_trend.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(annual["year"], annual["crime_incidents"] / 1000, marker="o")
    ax.set_title("Distinct crime incidents by year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Incidents (thousands)")
    ax.set_xticks(annual["year"])
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "crime_annual_trend.png", dpi=180)
    plt.close(fig)

    top_dept = department_table.head(8).sort_values("share_percent")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(top_dept["department"].astype(str), top_dept["share_percent"])
    ax.set_title("Share of MC311 requests by department")
    ax.set_xlabel("Share of requests (%)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "department_share.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(closure_distribution["resolution_group"], closure_distribution["percent"])
    ax.set_title("Closed-request resolution time")
    ax.set_xlabel("Share of closed requests (%)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "closure_distribution.png", dpi=180)
    plt.close(fig)

    if not sla_table.empty:
        selected = sla_table[sla_table["department"].isin(SLA_DEPARTMENTS)].sort_values("on_time_percent")
        fig, ax = plt.subplots(figsize=(9, 5.2))
        ax.barh(selected["department"].astype(str), selected["on_time_percent"])
        ax.set_title("Field-service requests closed within SLA")
        ax.set_xlabel("Closed within SLA (%)")
        ax.set_xlim(0, 105)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures_dir / "sla_by_department.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(monthly_table["year_month"], monthly_table["mc311_requests"], label="MC311 requests")
    ax.plot(monthly_table["year_month"], monthly_table["crime_incidents"], label="Crime incidents")
    ax.set_title("Monthly MC311 requests and distinct crime incidents")
    ax.set_xlabel("Month")
    ax.set_ylabel("Recorded counts")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    tick_positions = list(range(0, len(monthly_table), 12))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(monthly_table["year_month"].iloc[tick_positions], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(figures_dir / "monthly_trends.png", dpi=180)
    plt.close(fig)


def build_snapshot_comparison(annual: pd.DataFrame, department_table: pd.DataFrame,
                              closure_distribution: pd.DataFrame, sla_table: pd.DataFrame,
                              crime_offenses: pd.DataFrame, tests: dict) -> pd.DataFrame:
    """Compare selected live metrics with rounded report snapshot values."""
    rows = []
    annual_lookup = annual.set_index("year")
    for year, baseline_thousands in REPORT_SNAPSHOT["mc311_annual_thousands"].items():
        live = float(annual_lookup.loc[year, "mc311_requests"] / 1000)
        rows.append({"metric": f"MC311 requests (thousands), {year}", "report_snapshot": baseline_thousands, "live_run": live, "difference": live - baseline_thousands})
    for year, baseline_thousands in REPORT_SNAPSHOT["crime_incidents_annual_thousands"].items():
        live = float(annual_lookup.loc[year, "crime_incidents"] / 1000)
        rows.append({"metric": f"Crime incidents (thousands), {year}", "report_snapshot": baseline_thousands, "live_run": live, "difference": live - baseline_thousands})

    dept_lookup = department_table.set_index("department")["share_percent"].to_dict()
    for department, baseline in REPORT_SNAPSHOT["department_share_percent"].items():
        if department in dept_lookup:
            rows.append({"metric": f"Department share (%), {department}", "report_snapshot": baseline, "live_run": float(dept_lookup[department]), "difference": float(dept_lookup[department] - baseline)})

    closure_lookup = closure_distribution.set_index("resolution_group")["percent"].to_dict()
    for label, baseline in REPORT_SNAPSHOT["closure_distribution_percent"].items():
        if label in closure_lookup:
            rows.append({"metric": f"Closure share (%), {label}", "report_snapshot": baseline, "live_run": float(closure_lookup[label]), "difference": float(closure_lookup[label] - baseline)})

    if not sla_table.empty:
        sla_lookup = sla_table.set_index("department")["on_time_percent"].to_dict()
        for department, baseline in REPORT_SNAPSHOT["sla_on_time_by_department_percent"].items():
            if department in sla_lookup:
                rows.append({"metric": f"Field-service on-time (%), {department}", "report_snapshot": baseline, "live_run": float(sla_lookup[department]), "difference": float(sla_lookup[department] - baseline)})

    if not sla_table.empty:
        live_sla_overall = float(sla_table["on_time_count"].sum() / sla_table["requests"].sum() * 100)
        baseline_sla_overall = REPORT_SNAPSHOT["sla_on_time_overall_percent"]
        rows.append({"metric": "Overall field-service on-time closure (%)", "report_snapshot": baseline_sla_overall, "live_run": live_sla_overall, "difference": live_sla_overall - baseline_sla_overall})

    if "kruskal_wallis" in tests:
        kw = tests["kruskal_wallis"]
        for metric, baseline_key, live_key in [
            ("Kruskal-Wallis H", "kruskal_wallis_H", "statistic_H"),
            ("Kruskal-Wallis epsilon-squared", "kruskal_epsilon_squared", "epsilon_squared"),
        ]:
            baseline = REPORT_SNAPSHOT[baseline_key]
            live = kw[live_key]
            rows.append({"metric": metric, "report_snapshot": baseline, "live_run": live, "difference": live - baseline})
    if "sla_chi_square" in tests:
        chi = tests["sla_chi_square"]
        for metric, baseline_key, live_key in [
            ("SLA department chi-square", "sla_chi_square", "chi_square"),
            ("SLA department Cramer's V", "sla_cramers_v", "cramers_v"),
        ]:
            baseline = REPORT_SNAPSHOT[baseline_key]
            live = chi[live_key]
            rows.append({"metric": metric, "report_snapshot": baseline, "live_run": live, "difference": live - baseline})

    if "monthly_correlations" in tests:
        live_month = tests["monthly_correlations"]
        for metric, baseline_key, live_key in [
            ("Monthly raw Spearman rho", "monthly_raw_rho", "raw_rho"),
            ("Monthly residual Spearman rho", "monthly_residual_rho", "residual_rho"),
            ("Monthly change Spearman rho", "monthly_change_rho", "change_rho"),
        ]:
            baseline = REPORT_SNAPSHOT[baseline_key]
            live = live_month[live_key]
            rows.append({"metric": metric, "report_snapshot": baseline, "live_run": live, "difference": live - baseline})
    if "zip_spearman" in tests:
        baseline = REPORT_SNAPSHOT["zip_spearman_rho"]
        live = tests["zip_spearman"]["rho"]
        rows.append({"metric": "ZIP-level raw Spearman rho", "report_snapshot": baseline, "live_run": live, "difference": live - baseline})
    property_rows = crime_offenses["crimename1"].astype("string").str.casefold().eq("property")
    if property_rows.any():
        live_property_share = float(property_rows.sum() / crime_offenses["crimename1"].notna().sum() * 100)
        baseline = REPORT_SNAPSHOT["property_offense_share_percent"]
        rows.append({"metric": "Property offense share (%)", "report_snapshot": baseline, "live_run": live_property_share, "difference": live_property_share - baseline})
    return pd.DataFrame(rows)


def save_outputs(results: dict, output_dir: Path) -> None:
    """Export analytical tables, tests, and metadata for GitHub/report reuse."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = results["tables"]
    for name, frame in tables.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(output_dir / f"{name}.csv", index=False)
    with open(output_dir / "statistical_test_details.json", "w", encoding="utf-8") as file:
        json.dump(results["test_details"], file, indent=2, default=str)
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as file:
        json.dump(results["metadata"], file, indent=2, default=str)
    with open(output_dir / "model_results.json", "w", encoding="utf-8") as file:
        json.dump(results.get("model_results", {}), file, indent=2, default=str)


def run_analysis(
    census_api_key: Optional[str] = None,
    refresh: bool = False,
    run_models: bool = True,
    output_dir: str = "outputs",
    cache_dir: str = "data_cache",
) -> dict:
    """Run the full DATA 205 workflow and return data frames and result objects."""
    extraction_utc = datetime.now(timezone.utc)
    extraction_local = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    output_path = Path(output_dir)
    cache_path = Path(cache_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("MONTGOMERY COUNTY DATA 205 FINAL PROJECT")
    print(f"Study period: {START_DATE} through December 31, 2025")
    print(f"Extraction timestamp (UTC): {extraction_utc.isoformat()}")
    print("Datasets: MC311 view jrcn-in39 and Crime dataset icn6-v9z3")
    print("=" * 78)

    mc_raw = fetch_socrata_dataset(
        dataset_id=MC311_DATASET_ID,
        date_field="created",
        required_fields=MC311_REQUIRED_FIELDS,
        optional_fields=MC311_OPTIONAL_FIELDS,
        order_fields=["created", "sr_num"],
        cache_dir=cache_path,
        refresh=refresh,
    )
    crime_raw = fetch_socrata_dataset(
        dataset_id=CRIME_DATASET_ID,
        date_field="start_date",
        required_fields=CRIME_REQUIRED_FIELDS,
        optional_fields=CRIME_OPTIONAL_FIELDS,
        order_fields=["start_date", "incident_id", "offence_code"],
        cache_dir=cache_path,
        refresh=refresh,
    )

    print("\nCleaning MC311 records...")
    mc311 = clean_mc311(mc_raw)
    print("Cleaning Crime offense records and identifying distinct incidents...")
    crime_offenses, crime_incidents = clean_crime(crime_raw)

    annual, _ = make_annual_tables(mc311, crime_incidents)
    department_table, department_without_dep, request_type_table = make_department_tables(mc311)
    closure_distribution = make_closure_distribution(mc311)
    sla_table, sla_year_table, resolution_by_department, sla_summary = make_sla_tables(mc311)
    crime_category = (
        crime_offenses.groupby("crimename1", dropna=False).size()
        .rename("offense_rows").reset_index().sort_values("offense_rows", ascending=False)
    )
    crime_category["share_percent"] = crime_category["offense_rows"] / crime_category["offense_rows"].sum() * 100
    crime_category_by_year = (
        crime_offenses.groupby(["year", "crimename1"], dropna=False).size()
        .rename("offense_rows").reset_index()
    )
    crime_district_by_year = (
        crime_incidents.groupby(["year", "district"], dropna=False).size()
        .rename("distinct_incidents").reset_index()
    )
    crime_district = (
        crime_incidents.groupby("district", dropna=False).size()
        .rename("distinct_incidents").reset_index().sort_values("distinct_incidents", ascending=False)
    )
    channel_by_year = (
        mc311.groupby(["year", "sr_subtype_cd"], dropna=False).size()
        .rename("requests").reset_index()
    )
    channel_by_year["share_percent"] = channel_by_year["requests"] / channel_by_year.groupby("year")["requests"].transform("sum") * 100
    zip_table = make_zip_table(mc311, crime_incidents)
    monthly_table = make_monthly_table(mc311, crime_incidents)
    descriptive_statistics = make_descriptive_statistics(mc311, crime_offenses, crime_incidents, sla_summary)
    cleaning_audit = make_cleaning_audit(mc_raw, mc311, crime_raw, crime_offenses, crime_incidents)

    tests_table, test_details = run_descriptive_tests(
        mc311, crime_incidents, department_table, sla_table, zip_table, monthly_table
    )

    population_table = pd.DataFrame()
    zip_population_table = pd.DataFrame()
    negative_binomial_results = {}
    if census_api_key and census_api_key.strip():
        print("\nDownloading 2024 ACS five-year ZCTA population (B01003)...")
        population_table = fetch_acs_zcta_population(census_api_key)
        zip_population_table = zip_table.merge(population_table, on="zip_code", how="inner")
        if not zip_population_table.empty:
            zip_population_table, negative_binomial_results = fit_negative_binomial(zip_population_table)
            per_capita_rho, per_capita_p = spearmanr(
                zip_population_table["mc311_per_1000"],
                zip_population_table["crime_per_1000"],
            )
            test_details["zip_per_capita_spearman"] = {
                "rho": float(per_capita_rho),
                "p_value": float(per_capita_p),
                "n": int(len(zip_population_table)),
            }
            tests_table = pd.concat([
                tests_table,
                pd.DataFrame([{
                    "analysis": "MC311 and crime rates per 1,000 residents by ZIP/ZCTA (Spearman)",
                    "statistic": float(per_capita_rho),
                    "p_value": float(per_capita_p),
                    "effect_size": float(per_capita_rho),
                    "effect_size_name": "Spearman rho",
                    "n": int(len(zip_population_table)),
                }]),
            ], ignore_index=True)
            print("Population-adjusted ZIP model:", negative_binomial_results["summary"])
        else:
            print("Warning: no matching ZIP/ZCTA population records were found.")
    else:
        print("\nCensus API key not supplied. Skipping ACS population rates and negative binomial model.")

    create_figures(annual, department_table, closure_distribution, sla_table, monthly_table, output_path)

    model_results = {}
    if run_models:
        print("\nFitting fixed-seed Kaplan-Meier and logistic regression samples...")
        model_results = fit_survival_and_logistic_models(mc311, extraction_local, output_path)
        if negative_binomial_results:
            model_results["negative_binomial"] = negative_binomial_results["summary"]
    else:
        print("\nOptional survival/logistic models skipped by configuration.")

    snapshot_comparison = build_snapshot_comparison(
        annual, department_table, closure_distribution, sla_table, crime_offenses, test_details
    )

    tables = {
        "annual_trends": annual,
        "mc311_department_share": department_table,
        "mc311_department_share_excluding_DEP": department_without_dep,
        "mc311_top_request_types": request_type_table,
        "mc311_closure_distribution": closure_distribution,
        "mc311_sla_by_department": sla_table,
        "mc311_sla_by_department_year": sla_year_table,
        "mc311_resolution_by_department": resolution_by_department,
        "crime_offense_categories": crime_category,
        "crime_offense_categories_by_year": crime_category_by_year,
        "crime_incidents_by_district": crime_district,
        "crime_incidents_by_district_year": crime_district_by_year,
        "mc311_intake_channel_by_year": channel_by_year,
        "zip_level_raw_counts": zip_table,
        "zip_level_population_adjusted": zip_population_table,
        "monthly_counts_and_residuals": monthly_table,
        "statistical_tests": tests_table,
        "negative_binomial_coefficients": negative_binomial_results.get("coefficients", pd.DataFrame()),
        "descriptive_statistics": descriptive_statistics,
        "cleaning_audit": cleaning_audit,
        "report_snapshot_comparison": snapshot_comparison,
    }
    metadata = {
        "project": "DATA 205 Montgomery County MC311 Service Requests and Crime",
        "mc311_dataset_id": MC311_DATASET_ID,
        "crime_dataset_id": CRIME_DATASET_ID,
        "start_date_inclusive": START_DATE,
        "end_date_exclusive": END_DATE_EXCLUSIVE,
        "extraction_timestamp_utc": extraction_utc.isoformat(),
        "mc311_rows_after_cleaning": int(len(mc311)),
        "mc311_unique_request_ids": int(mc311["sr_num"].nunique()),
        "mc311_open_requests": int((~mc311["is_closed"]).sum()),
        "mc311_records_with_zip_percent": float(mc311["zip_code"].notna().mean() * 100),
        "crime_offense_rows_after_cleaning": int(len(crime_offenses)),
        "distinct_crime_incidents": int(crime_incidents["incident_id"].nunique()),
        "crime_rows_with_valid_incident_id": int(crime_offenses["incident_id"].notna().sum()),
        "field_service_requests_sla_ge_2": int(mc311["field_service"].sum()),
        "field_service_closed_with_sla_outcome": int(sla_summary.get("n_field_service_closed", 0)),
        "field_service_on_time_percent": sla_summary.get("overall_on_time_percent"),
        "zip_codes_in_raw_inner_join": int(len(zip_table)),
        "zip_zcta_population_matches": int(len(zip_population_table)),
        "model_random_seed": RANDOM_SEED,
        "model_sample_size_limit": MODEL_SAMPLE_SIZE,
        "survival_sample_size_limit": SURVIVAL_SAMPLE_SIZE,
        "report_snapshot_date": REPORT_SNAPSHOT["snapshot_date"],
        "interpretation_note": "Live data can differ from the November 17, 2026 report snapshot because county records are updated.",
    }

    results = {
        "tables": tables,
        "test_details": test_details,
        "model_results": model_results,
        "metadata": metadata,
        "sla_summary": sla_summary,
        "negative_binomial_results": negative_binomial_results,
    }
    save_outputs(results, output_path)
    interpretation = build_interpretation_text(annual, department_table, closure_distribution, sla_summary, test_details, metadata)
    (output_path / "results_interpretation.md").write_text(interpretation, encoding="utf-8")

    # Save refreshed cleaned data so that subsequent model or chart work does
    # not require another API download. The raw API cache remains in data_cache.
    cleaned_dir = output_path / "cleaned_data"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    mc311.to_parquet(cleaned_dir / "mc311_cleaned_2017_2025.parquet", index=False)
    crime_offenses.to_parquet(cleaned_dir / "crime_offense_rows_2017_2025.parquet", index=False)
    crime_incidents.to_parquet(cleaned_dir / "crime_distinct_incidents_2017_2025.parquet", index=False)

    print("\nKEY RESULTS FROM THIS RUN")
    print(annual.to_string(index=False))
    print("\nTop MC311 departments:")
    print(department_table.head(8).to_string(index=False))
    print("\nClosure distribution:")
    print(closure_distribution.to_string(index=False))
    print("\nField-service SLA summary:", sla_summary)
    print("\nStatistical tests:")
    print(tests_table.to_string(index=False))
    print(f"\nAll outputs saved under: {output_path.resolve()}")
    print("Remember: compare the live results with report_snapshot_comparison.csv; do not expect exact equality after source updates.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DATA 205 Montgomery County project analysis.")
    parser.add_argument("--census-api-key", default=os.getenv("CENSUS_API_KEY"), help="Census API key; alternatively set CENSUS_API_KEY.")
    parser.add_argument("--refresh", action="store_true", help="Re-download source datasets instead of using cached Parquet data.")
    parser.add_argument("--skip-models", action="store_true", help="Skip Kaplan-Meier and logistic regression models.")
    parser.add_argument("--output-dir", default="outputs", help="Folder for tables, charts, and run metadata.")
    parser.add_argument("--cache-dir", default="data_cache", help="Folder for cached Socrata extracts.")
    args = parser.parse_args()
    run_analysis(
        census_api_key=args.census_api_key,
        refresh=args.refresh,
        run_models=not args.skip_models,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
