"""
=============================================================
  energy-forecast — Step 1 : Data Ingestion
  Transforms When2Heat raw data into model-ready dataset.
=============================================================

HOW TO USE:
  1. Download When2Heat CSV:
     https://data.open-power-system-data.org/when2heat/latest/when2heat.csv
  2. Save it as:  data/raw/when2heat_raw.csv
  3. Run:         python 01_ingest.py
  4. Output:      data/processed/dataset.csv
=============================================================
"""

import os
import sys
import shutil
import requests
import numpy as np
import pandas as pd
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────
RAW_PATH       = Path("data/raw/when2heat_raw.csv")
PROCESSED_PATH = Path("data/processed/dataset.csv")
WHEN2HEAT_URL  = "https://data.open-power-system-data.org/when2heat/latest/when2heat.csv"

# ── Regions (generic names, weighted by population proxy) ──
REGIONS = {
    "Region_A": {"weight": 1.00, "t_offset":  0.0},
    "Region_B": {"weight": 0.55, "t_offset": +3.6},
    "Region_C": {"weight": 0.22, "t_offset": -1.7},
    "Region_D": {"weight": 0.28, "t_offset": +0.8},
    "Region_E": {"weight": 0.42, "t_offset": -1.4},
}
TOTAL_WEIGHT = sum(r["weight"] for r in REGIONS.values())


# ──────────────────────────────────────────────────────────
# 1. DOWNLOAD
# ──────────────────────────────────────────────────────────
def download_raw():
    if RAW_PATH.exists():
        print(f"[ingest] Raw file already present: {RAW_PATH} ({RAW_PATH.stat().st_size / 1e6:.1f} MB)")
        return

    print(f"[ingest] Attempting download from {WHEN2HEAT_URL} ...")
    try:
        r = requests.get(WHEN2HEAT_URL, timeout=60, stream=True)
        r.raise_for_status()
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RAW_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"[ingest] Downloaded: {RAW_PATH} ({RAW_PATH.stat().st_size / 1e6:.1f} MB)")
    except Exception as e:
        print(f"[ingest] Auto-download failed: {e}")
        print()
        print("=" * 60)
        print("MANUAL DOWNLOAD REQUIRED:")
        print(f"  URL : {WHEN2HEAT_URL}")
        print(f"  Save as : {RAW_PATH}")
        print()
        print("  OR via Kaggle CLI:")
        print("  kaggle datasets download matthewjansen/when2heat-european-heating-demand-dataset")
        print("  unzip *.zip && mv *.csv data/raw/when2heat_raw.csv")
        print("=" * 60)
        sys.exit(1)


# ──────────────────────────────────────────────────────────
# 2. PARSE WHEN2HEAT
# ──────────────────────────────────────────────────────────
def parse_when2heat() -> tuple[pd.DataFrame, list]:
    print(f"[ingest] Parsing {RAW_PATH} ...")

    try:
        df = pd.read_csv(RAW_PATH, low_memory=False)
    except Exception:
        df = pd.read_csv(RAW_PATH, sep=";", low_memory=False)

    print(f"[ingest] Raw shape: {df.shape}")

    # Detect timestamp column
    time_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ["time", "date", "utc"])),
        df.columns[0]
    )
    print(f"[ingest] Timestamp column: '{time_col}'")

    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=[time_col])
    df["date"] = df[time_col].dt.tz_localize(None).dt.normalize()

    # France columns
    fr_cols = [c for c in df.columns if c.upper().startswith("FR_")]
    if not fr_cols:
        print("[ingest] No FR_ prefix found — using all numeric columns")
        fr_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    print(f"[ingest] France columns found: {fr_cols}")

    for c in fr_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Aggregate hourly → daily
    # When2Heat values are in GW (instantaneous power) → use MEAN not SUM
    # SUM would multiply by nb_hours and create artificially huge values
    agg = {c: "mean" for c in fr_cols}
    df_daily = df.groupby("date")[fr_cols].agg(agg).reset_index()

    # Remove days with zero national demand (data gaps)
    demand_col = next((c for c in fr_cols if "heat_demand_total" in c.lower()), None)
    if demand_col:
        before = len(df_daily)
        df_daily = df_daily[df_daily[demand_col] > 0].copy()
        print(f"[ingest] Removed {before - len(df_daily)} zero/missing demand days")

    print(f"[ingest] Daily shape: {df_daily.shape}")
    return df_daily, fr_cols


# ──────────────────────────────────────────────────────────
# 3. MAP TO MODEL FORMAT
# ──────────────────────────────────────────────────────────
def build_dataset(df_daily: pd.DataFrame, fr_cols: list) -> pd.DataFrame:
    print("[ingest] Building region dataset ...")

    # Flexible column mapping
    # Priority: heat_demand_* columns over heat_profile_* (profiles are normalized 0-1, not MWh)
    col_map = {}
    for c in fr_cols:
        cl = c.lower()
        # Skip profile columns (normalized 0-1) — we want demand columns (MWh)
        if "profile" in cl:
            continue
        if "total" in cl and "heat" in cl:              col_map["demand_total"] = c
        elif "sfh" in cl and "space" in cl:             col_map["demand_sfh"]   = c
        elif "mfh" in cl and "space" in cl:             col_map["demand_mfh"]   = c
        elif "com" in cl and "space" in cl:             col_map["demand_com"]   = c
        elif "water" in cl and "demand" in cl and "sfh" not in cl and "mfh" not in cl and "com" not in cl:
            col_map["demand_dhw"] = c
        elif "temp" in cl:                              col_map["temperature"]  = c
        elif "wind" in cl:                              col_map["wind"]         = c

    if "demand_total" not in col_map and fr_cols:
        col_map["demand_total"] = fr_cols[0]

    print(f"[ingest] Column mapping: {col_map}")

    np.random.seed(42)
    records = []

    for _, row in df_daily.iterrows():
        date = row["date"]
        doy  = pd.Timestamp(date).day_of_year

        # National temperature (fallback: seasonal sine)
        t_nat = row.get(col_map.get("temperature", ""), np.nan)
        if pd.isna(t_nat):
            t_nat = 12.2 - 9.5 * np.cos(2 * np.pi * (doy - 15) / 365)

        wind_nat = abs(row.get(col_map.get("wind", ""), 15.0)) or 15.0

        # National demand
        d_total = row.get(col_map.get("demand_total", ""), np.nan)
        d_sfh   = row.get(col_map.get("demand_sfh",   ""), np.nan)
        d_mfh   = row.get(col_map.get("demand_mfh",   ""), np.nan)
        d_com   = row.get(col_map.get("demand_com",   ""), np.nan)
        d_dhw   = row.get(col_map.get("demand_dhw",   ""), np.nan)

        for region, params in REGIONS.items():
            w   = params["weight"] / TOTAL_WEIGHT
            t_r = t_nat + params["t_offset"] + np.random.normal(0, 0.5)
            dju = max(0.0, 18.0 - t_r)

            if not pd.isna(d_total):
                r_total = d_total * w * params["weight"]
                r_sfh   = (d_sfh * w * params["weight"]) if not pd.isna(d_sfh) else r_total * 0.42
                r_mfh   = (d_mfh * w * params["weight"]) if not pd.isna(d_mfh) else r_total * 0.28
                r_com   = (d_com * w * params["weight"]) if not pd.isna(d_com) else r_total * 0.18
                r_dhw   = (d_dhw * w * params["weight"]) if not pd.isna(d_dhw) else r_total * 0.12
            else:
                r_total = max(0, 300 * params["weight"] + 80 * dju * params["weight"])
                r_sfh, r_mfh = r_total * 0.42, r_total * 0.28
                r_com, r_dhw = r_total * 0.18, r_total * 0.12

            delivery = 1 if (dju > 12 and np.random.rand() < 0.15) or \
                            (dju > 6  and np.random.rand() < 0.05) else 0

            records.append({
                "date":               date,
                "region":             region,
                "t_max_c":            round(t_r + np.random.uniform(3, 6), 1),
                "t_min_c":            round(t_r - np.random.uniform(3, 6), 1),
                "t_moy_c":            round(t_r, 1),
                "wind_speed_kmh":     round(wind_nat, 1),
                "dju":                round(dju, 2),
                "demand_sfh_mwh":     round(max(0, r_sfh),   1),
                "demand_mfh_mwh":     round(max(0, r_mfh),   1),
                "demand_com_mwh":     round(max(0, r_com),   1),
                "demand_dhw_mwh":     round(max(0, r_dhw),   1),
                "demand_total_mwh":   round(max(0, r_total), 1),
                "delivery_flag":      delivery,
                "delivery_qty_l":     round(delivery * np.random.uniform(2000, 8000) * params["weight"], 0),
            })

    df_out = pd.DataFrame(records).sort_values(["region", "date"]).reset_index(drop=True)
    return df_out


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  energy-forecast — Step 1: Ingestion")
    print("=" * 60)

    download_raw()
    df_daily, fr_cols = parse_when2heat()
    df_out = build_dataset(df_daily, fr_cols)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Backup existing file if present
    if PROCESSED_PATH.exists():
        backup = PROCESSED_PATH.with_suffix(".backup.csv")
        shutil.copy(PROCESSED_PATH, backup)
        print(f"[ingest] Existing file backed up → {backup}")

    df_out.to_csv(PROCESSED_PATH, index=False)
    print(f"[ingest] Saved → {PROCESSED_PATH}  ({df_out.shape[0]:,} rows × {df_out.shape[1]} cols)")

    # Sanity check
    r_a_jan = df_out[(pd.to_datetime(df_out.date).dt.month == 1) & (df_out.region == "Region_A")]
    r_a_jul = df_out[(pd.to_datetime(df_out.date).dt.month == 7) & (df_out.region == "Region_A")]
    print(f"[ingest] Sanity — Region_A Jan: {r_a_jan.t_moy_c.mean():.1f}°C | Jul: {r_a_jul.t_moy_c.mean():.1f}°C")

    print()
    print("=" * 60)
    print("  NEXT STEP: python 02_model.py")
    print("=" * 60)