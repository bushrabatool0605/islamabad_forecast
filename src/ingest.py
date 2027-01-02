"""Hourly ingestion / feature pipeline.

1. Fetch the current hour from OpenWeather, AQICN and Open-Meteo (each source separately: one failing source
   never stops the run; the gap is filled by the documented imputation).
2. Append the row to the raw observations, rebuild features for the recent window with the SAME code as the backfill.
3. Targets: target_X(t) = X(t+24h). Rows from 24h ago get their target as soon as the new hour arrives;
   the newest 24 rows keep empty targets and are used for forecasting only.
4. Upsert the last 72 feature rows (primary key = timestamp, so repeated runs never create duplicates).

  python ingest.py --store local        # CSV files (testing)
  python ingest.py --store hopsworks    # Feature Store (GitHub Actions / Colab)
"""
import argparse
from datetime import datetime, timezone
import pandas as pd
from features import METRICS, RAW_CSV, ROOT, build_features
import fetch

WINDOW_HOURS = 24 * 8        # history used to rebuild rolling features (8 days)
UPSERT_ROWS = 72
HORIZON = 24
RAW_COLUMNS = ["timestamp", "ow_temp", "ow_humidity", "ow_wind_speed", "ow_wind_deg", "ow_rain_1h", "ow_pm25", "ow_pm10",
               "aqicn_aqi", "om_uv_index", "om_rain_prob"]
SOURCES = [("openweather", fetch.fetch_openweather), ("aqicn", fetch.fetch_aqicn), ("openmeteo", fetch.fetch_openmeteo)]


def fetch_now(now=None):
    """Returns (one-row raw DataFrame, list of failed sources)."""
    now = pd.Timestamp(now or datetime.now(timezone.utc)).floor("h")
    row, failed = {"timestamp": now}, []
    for name, fn in SOURCES:
        try:
            row.update(fn())
        except Exception as e:
            failed.append(f"{name}: {type(e).__name__}: {str(e)[:80]}")
    return pd.DataFrame([row]).reindex(columns=RAW_COLUMNS), failed     # always the full raw schema (missing source = NaN)


CATCHUP_HOURS = 24 * 7


def catch_up(history: pd.DataFrame, now, fetch=None):
    """GitHub's scheduler skips runs, so some hours were never observed. Fill the missing hours of the last 7 days
    from Open-Meteo (the same source as the backfill). Returns (rows to add, number of missing hours)."""
    now = pd.Timestamp(now).floor("h")
    expected = pd.date_range(now - pd.Timedelta(hours=CATCHUP_HOURS), now - pd.Timedelta(hours=1), freq="h")
    have = set(pd.to_datetime(history["timestamp"], utc=True)) if len(history) else set()
    missing = [t for t in expected if t not in have]
    if not missing:
        return pd.DataFrame(columns=RAW_COLUMNS), 0
    try:
        import backfill
        rows = (fetch or backfill.fetch_recent)(days=8)
        rows["timestamp"] = pd.to_datetime(rows["timestamp"], utc=True)
        got = rows[rows["timestamp"].isin(missing)].reindex(columns=RAW_COLUMNS)
        return got, len(missing)
    except Exception as e:
        print(f"WARNING catch-up from Open-Meteo failed ({type(e).__name__}: {str(e)[:200]}); gaps stay imputed")
        return pd.DataFrame(columns=RAW_COLUMNS), len(missing)


def add_targets(feats: pd.DataFrame) -> pd.DataFrame:
    out = feats.copy()
    for m in METRICS:
        out[f"target_{m}"] = out[m].shift(-HORIZON)
    return out


def long_gap_hours(window_ts: pd.Series, max_fill=6) -> pd.Series:
    """Hours (UTC) inside runs of MISSING raw observations longer than max_fill: imputation must not invent them."""
    full = pd.date_range(window_ts.min(), window_ts.max(), freq="h")
    missing = pd.Series(~full.isin(window_ts), index=full)
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    return missing & (run_len > max_fill)


def update_features(raw_history: pd.DataFrame, new_row: pd.DataFrame):
    """Pure function (no I/O). Returns (raw table, feature rows to STORE, feature rows for FORECASTING (continuous,
    imputed gaps kept), number of imputed outage hours among the last 47 hours)."""
    raw = pd.concat([raw_history, new_row], ignore_index=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw.groupby("timestamp", as_index=False).last().sort_values("timestamp")   # newest value per hour wins
    window = raw[raw["timestamp"] > raw["timestamp"].max() - pd.Timedelta(hours=WINDOW_HOURS)]
    if len(window) < 48:
        print(f"WARNING: only {len(window)} hours of recent history; features and forecast will be incomplete")
    feats_all = add_targets(build_features(window))
    bad = long_gap_hours(window["timestamp"]).reindex(feats_all.index, fill_value=False)
    feats = feats_all.copy()
    if bad.any():                       # outage longer than 6h: never STORE invented rows or targets built from them
        print(f"WARNING: {int(bad.sum())} hours inside an outage longer than 6h are NOT stored (no imputed training data)")
        tcols = [f"target_{m}" for m in METRICS]
        feats.loc[bad.shift(-HORIZON, fill_value=False).values, tcols] = float("nan")
        feats = feats[~bad.values]
    # For FORECASTING the imputed rows are kept in memory so the table stays continuous (forecast is marked degraded)
    imputed_recent = int(bad.iloc[-(HORIZON + 23):].sum())
    return raw, feats.tail(UPSERT_ROWS), feats_all.tail(UPSERT_ROWS), imputed_recent


# ----------------------------------------------------------------------------- stores
class LocalStore:
    feat_csv = ROOT / "data" / "processed" / "features_live.csv"

    def read_raw(self):
        return pd.read_csv(RAW_CSV) if RAW_CSV.exists() else pd.DataFrame(columns=["timestamp"])

    def write(self, new_row, feats):
        old = self.read_raw()
        pd.concat([old, new_row]).groupby("timestamp", as_index=False).last().to_csv(RAW_CSV, index=False)
        old_f = pd.read_csv(self.feat_csv, index_col=0, parse_dates=True) if self.feat_csv.exists() else feats.iloc[:0]
        merged = pd.concat([old_f, feats])
        merged[~merged.index.duplicated(keep="last")].sort_index().to_csv(self.feat_csv)


class HopsStore:
    def __init__(self, project=None, fs=None):
        if fs is None:
            from hopsworks_utils import connect
            project, fs = connect()
        self.project, self.fs = project, fs

    def read_features(self):
        from hopsworks_utils import read_features
        return read_features(self.fs)

    def read_raw(self):
        from hopsworks_utils import read_raw
        return read_raw(self.fs).reset_index()

    def write(self, new_row, feats):
        from hopsworks_utils import upload_raw, upload_features
        upload_raw(self.fs, new_row, wait=False)
        upload_features(self.fs, feats, wait=False)


def run_ingest(store, now=None):
    new_row, failed = fetch_now(now)
    history = store.read_raw()
    catch, n_missing = catch_up(history, new_row["timestamp"].iloc[0])
    to_store = pd.concat([catch, new_row], ignore_index=True) if len(catch) else new_row
    raw, feats, feats_fc, imputed_recent = update_features(history, to_store)
    store.write(to_store, feats)
    print(f"catch-up: {n_missing} hours of the last 7 days had no observation, {len(catch)} filled from Open-Meteo")
    last72 = raw[raw["timestamp"] > raw["timestamp"].max() - pd.Timedelta(hours=72)]
    print(f"raw continuity: {len(last72)} of the last 72 hours have an observation; imputed outage hours in the last 47h: {imputed_recent}")
    n_targets = int(feats["target_aqi"].notna().sum())
    print(f"ingest {new_row['timestamp'].iloc[0]:%Y-%m-%d %H:%M} UTC | failed sources: {failed or 'none'} | "
          f"raw rows: {len(raw)} | upserted: {len(feats)} feature rows ({n_targets} with targets, {len(feats) - n_targets} forecast-only)")
    return {"failed_sources": failed, "raw": raw, "features": feats, "features_forecast": feats_fc,
            "imputed_recent_hours": imputed_recent, "catchup_missing": n_missing, "catchup_filled": len(catch), "new_row": new_row}


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", choices=["local", "hopsworks"], default="local")
    a = ap.parse_args()
    run_ingest(LocalStore() if a.store == "local" else HopsStore())