"""Fuse sources, impute missing values, add time + derived features."""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "observations.csv"
FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"

METRICS = ["aqi", "temperature", "precipitation", "rain_prob", "humidity", "uv_index", "wind_speed", "wind_direction"]

# EPA PM2.5 breakpoints: (conc_low, conc_high, aqi_low, aqi_high)
_PM25_BP = [(0, 12.0, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
            (55.5, 150.4, 151, 200), (150.5, 250.4, 201, 300),
            (250.5, 350.4, 301, 400), (350.5, 500.4, 401, 500)]


def pm25_to_aqi(c):
    if pd.isna(c):
        return np.nan
    for lo, hi, a_lo, a_hi in _PM25_BP:
        if c <= hi:
            return (a_hi - a_lo) / (hi - lo) * (c - lo) + a_lo
    return 500.0


def fuse(raw: pd.DataFrame) -> pd.DataFrame:
    """One clean record per timestamp.
    - AQI: AQICN first (priority), fallback = AQI computed from OpenWeather PM2.5.
      Both are also kept as separate features.
    - Weather: OpenWeather; UV + rain probability: Open-Meteo.
    """
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
    df = df.asfreq("h")  # one row per hour; gaps become NaN

    out = pd.DataFrame(index=df.index)
    out["aqi_aqicn"] = df.get("aqicn_aqi")
    out["aqi_ow"] = df.get("ow_pm25").map(pm25_to_aqi)
    out["aqi"] = out["aqi_aqicn"].fillna(out["aqi_ow"])
    out["pm25"] = df.get("ow_pm25")
    out["pm10"] = df.get("ow_pm10")
    out["temperature"] = df.get("ow_temp")
    out["precipitation"] = df.get("ow_rain_1h")
    out["rain_prob"] = df.get("om_rain_prob")
    out["humidity"] = df.get("ow_humidity")
    out["uv_index"] = df.get("om_uv_index")
    out["wind_speed"] = df.get("ow_wind_speed")
    out["wind_direction"] = df.get("ow_wind_deg")
    return out


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Documented strategy:
    1. Short gaps (<=6h): linear interpolation (wind direction: forward fill, it is circular).
    2. Remaining gaps at the edges: forward then backward fill.
    3. Precipitation with no data = 0.
    """
    df = df.copy()
    df["precipitation"] = df["precipitation"].fillna(0.0)
    df["wind_direction"] = df["wind_direction"].ffill(limit=6)
    others = [c for c in df.columns if c != "wind_direction"]
    df[others] = df[others].interpolate(method="time", limit=6, limit_direction="both")
    n = int(df[others].isna().sum().sum())
    if n:
        print(f"WARNING: {n} values still missing after interpolation (gap > 6h); filled by ffill/bfill")
    return df.ffill().bfill()


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df.index.hour
    df["day"] = df.index.day
    df["month"] = df.index.month
    df["dayofweek"] = df.index.day_of_week
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    rad = np.deg2rad(df["wind_direction"])  # direction is circular
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["aqi", "temperature", "humidity", "wind_speed", "uv_index", "precipitation"]:
        df[f"{col}_diff1"] = df[col].diff(1)                   # rate of change (1h)
        df[f"{col}_diff3"] = df[col].diff(3)                   # rate of change (3h)
        df[f"{col}_roll6"] = df[col].rolling(6, min_periods=1).mean()
        df[f"{col}_roll24"] = df[col].rolling(24, min_periods=1).mean()
    return df


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = fuse(raw)
    df = impute(df)
    df = add_time_features(df)
    df = add_derived_features(df)
    return df


def run_local():
    """Fetch now, append to raw CSV, rebuild features from all raw history."""
    from fetch import fetch_all
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = fetch_all()
    raw = pd.concat([pd.read_csv(RAW_CSV), new]) if RAW_CSV.exists() else new
    raw = raw.drop_duplicates("timestamp", keep="last")
    raw.to_csv(RAW_CSV, index=False)
    feats = build_features(raw)
    feats.to_csv(FEATURES_CSV)
    print(f"raw rows: {len(raw)} | feature rows: {len(feats)} | columns: {feats.shape[1]}")
    print(feats.tail(1).T)


if __name__ == "__main__":
    run_local()