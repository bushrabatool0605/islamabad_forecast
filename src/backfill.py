"""Backfill: build historical training data with the SAME feature pipeline, plus 24h-ahead targets."""
import requests
import pandas as pd
from datetime import datetime, timezone, timedelta
from config import LAT, LON, HORIZON_HOURS
from features import build_features, METRICS, RAW_CSV, ROOT

PROCESSED = ROOT / "data" / "processed"
DAYS = 365        # 1 year of history so models see all seasons
RECENT_DAYS = 10  # forecast API covers the last days that ERA5 (archive) does not have yet


def _get(url, variables, **params):
    r = requests.get(url, params={
        "latitude": LAT, "longitude": LON, "hourly": ",".join(variables),
        "timezone": "UTC", **params}, timeout=120)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    return df.set_index("timestamp")


def _hourly(url, variables, **extra):
    """Recent days (past_days) - forecast-type endpoints."""
    return _get(url, variables, past_days=RECENT_DAYS, forecast_days=1, **extra)


def _range(url, variables, start, end, **extra):
    """Long history between two dates."""
    return _get(url, variables, start_date=str(start), end_date=str(end), **extra)


def _archive(start, end):
    """ERA5 historical weather (Archive API) for the older part."""
    return _range("https://archive-api.open-meteo.com/v1/archive",
                  ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "wind_direction_10m"],
                  start, end, wind_speed_unit="ms")


def fetch_history() -> pd.DataFrame:
    """Return history in the SAME raw schema as fetch.py (so features.py works unchanged)."""
    today = datetime.now(timezone.utc).date()
    w = _hourly("https://api.open-meteo.com/v1/forecast",
                ["temperature_2m", "relative_humidity_2m", "precipitation",
                 "precipitation_probability", "wind_speed_10m", "wind_direction_10m"],
                wind_speed_unit="ms")  # m/s, same unit as OpenWeather
    w = w.combine_first(_archive(today - timedelta(days=DAYS), today - timedelta(days=7)))
    a = _range("https://air-quality-api.open-meteo.com/v1/air-quality",
               ["pm10", "pm2_5", "us_aqi", "uv_index"], today - timedelta(days=DAYS), today)
    df = w.join(a, how="outer")
    now = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    df = df[df.index <= now]  # drop future hours
    return _to_raw(df)


def _to_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Open-Meteo hourly columns -> the raw schema used everywhere else (same as the live ingestion)."""
    rain_prob = df["precipitation_probability"].fillna((df["precipitation"] > 0).astype(float) * 100)
    return pd.DataFrame({
        "timestamp": df.index,
        "ow_temp": df["temperature_2m"].values,
        "ow_humidity": df["relative_humidity_2m"].values,
        "ow_wind_speed": df["wind_speed_10m"].values,
        "ow_wind_deg": df["wind_direction_10m"].values,
        "ow_rain_1h": df["precipitation"].values,
        "ow_pm25": df["pm2_5"].values,
        "ow_pm10": df["pm10"].values,
        "aqicn_aqi": df["us_aqi"].values,   # AQICN has no history -> Open-Meteo US AQI as proxy
        "om_uv_index": df["uv_index"].values,
        "om_rain_prob": rain_prob.values,
    })


def fetch_recent(days=8) -> pd.DataFrame:
    """Last `days` days from Open-Meteo in the raw schema. The hourly job uses it to fill hours that a skipped
    scheduled run never observed."""
    w = _get("https://api.open-meteo.com/v1/forecast",
             ["temperature_2m", "relative_humidity_2m", "precipitation", "precipitation_probability",
              "wind_speed_10m", "wind_direction_10m"],
             past_days=days, forecast_days=1, wind_speed_unit="ms")
    a = _get("https://air-quality-api.open-meteo.com/v1/air-quality", ["pm10", "pm2_5", "us_aqi", "uv_index"],
             past_days=days, forecast_days=1)
    df = w.join(a, how="outer")
    df = df[df.index <= pd.Timestamp(datetime.now(timezone.utc)).floor("h")]
    return _to_raw(df)


def make_targets(feats: pd.DataFrame):
    """target_X(t) = X(t + 24h). Newest 24 rows have no target -> forecasting only."""
    df = feats.copy()
    for m in METRICS:
        df[f"target_{m}"] = df[m].shift(-HORIZON_HOURS)
    target_cols = [f"target_{m}" for m in METRICS]
    train = df.dropna(subset=target_cols).dropna()      # drops warm-up NaNs (diff features) too
    forecast_rows = df.tail(HORIZON_HOURS)              # newest 24h, no target
    return train, forecast_rows


def run():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    hist = fetch_history()
    if RAW_CSV.exists():  # live values win; backfill fills only what is missing
        old = pd.read_csv(RAW_CSV)
        old["timestamp"] = pd.to_datetime(old["timestamp"], utc=True)
        raw = pd.concat([old, hist]).groupby("timestamp", as_index=False).first()
    else:
        raw = hist
    raw = raw.sort_values("timestamp")
    raw.to_csv(RAW_CSV, index=False)

    feats = build_features(raw)
    train, forecast_rows = make_targets(feats)
    train.to_csv(PROCESSED / "training.csv")
    forecast_rows.to_csv(PROCESSED / "forecast_input.csv")
    print(f"raw: {len(raw)} | training rows: {len(train)} | forecast-only rows: {len(forecast_rows)}")
    print(f"training range: {train.index.min()} -> {train.index.max()}")
    print("missing in raw:\n", raw.isna().sum()[lambda s: s > 0])


if __name__ == "__main__":
    run()