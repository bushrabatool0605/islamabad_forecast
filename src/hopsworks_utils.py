"""Hopsworks helpers: login, upload raw + feature data, read features back."""
import os
import pandas as pd
from dotenv import load_dotenv
from features import RAW_CSV, ROOT

load_dotenv()
PROCESSED = ROOT / "data" / "processed"
# HOPS_WRITE_MODE=stream (in .env) = write through Kafka (HUDI + streaming API): the Python client then never
# has to reach the HopsFS/HDFS ports directly. Default = direct Delta write (works from Colab / most clouds).
WRITE_MODE = os.getenv("HOPS_WRITE_MODE", "delta").lower()
RAW_FG, FEATURE_FG = "weather_aqi_raw", "weather_features"
VERSION = 4 if WRITE_MODE == "stream" else 3


def fg_options():
    """Extra arguments for get_or_create_feature_group depending on the write mode."""
    return {"time_travel_format": "HUDI", "stream": True} if WRITE_MODE == "stream" else {}


def _clean_host(h):
    """.env may hold a full link; hopsworks.login wants only the hostname."""
    if not h:
        return None
    return h.replace("https://", "").replace("http://", "").split("/")[0].strip() or None


def connect():
    import hopsworks
    kwargs = {"api_key_value": os.getenv("HOPSWORKS_API_KEY")}
    host = _clean_host(os.getenv("HOPSWORKS_HOST"))
    if host:
        kwargs["host"] = host
    if os.getenv("HOPSWORKS_PROJECT"):
        kwargs["project"] = os.getenv("HOPSWORKS_PROJECT")
    project = hopsworks.login(**kwargs)
    return project, project.get_feature_store()


def _to_hops(df: pd.DataFrame) -> pd.DataFrame:
    """Timestamp index -> 'ts' column (tz-naive UTC); Hopsworks wants lowercase simple names."""
    df = df.copy()
    if "timestamp" in df.columns:
        df = df.rename(columns={"timestamp": "ts"})
    else:
        df.index.name = "ts"
        df = df.reset_index()
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    df.columns = [c.lower() for c in df.columns]
    # Hopsworks fixes the column types of a feature group on first insert. APIs return whole numbers
    # as ints one hour and floats the next, so every non-time column is always sent as float64.
    num = [c for c in df.columns if c != "ts"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").astype("float64")
    return df


def _from_hops(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)      # works whether Hopsworks returns naive or tz-aware times
    return df.sort_values("ts").set_index("ts").rename_axis("timestamp")


def _fg(fs, name, desc):
    return fs.get_or_create_feature_group(
        name=name, version=VERSION, description=desc,
        primary_key=["ts"], event_time="ts", online_enabled=True, **fg_options())


def upload_raw(fs, raw: pd.DataFrame, wait=True):
    fg = _fg(fs, RAW_FG, "Raw hourly observations (OpenWeather, AQICN, Open-Meteo) for Islamabad")
    fg.insert(_to_hops(raw), write_options={"wait_for_job": wait})


def upload_features(fs, feats: pd.DataFrame, wait=True):
    fg = _fg(fs, FEATURE_FG, "Engineered features + 24h-ahead targets (newest 24h have NaN targets)")
    fg.insert(_to_hops(feats), write_options={"wait_for_job": wait})


def read_features(fs) -> pd.DataFrame:
    return _from_hops(fs.get_feature_group(FEATURE_FG, VERSION).read())


def read_raw(fs) -> pd.DataFrame:
    return _from_hops(fs.get_feature_group(RAW_FG, VERSION).read())


def local_feature_table() -> pd.DataFrame:
    """Training rows (with targets) + newest 24 rows (targets NaN) = full feature table."""
    train = pd.read_csv(PROCESSED / "training.csv", index_col=0, parse_dates=True)
    fcast = pd.read_csv(PROCESSED / "forecast_input.csv", index_col=0, parse_dates=True)
    return pd.concat([train, fcast]).loc[lambda d: ~d.index.duplicated(keep="first")].sort_index()


if __name__ == "__main__":
    project, fs = connect()
    print("Connected to project:", project.name)
    raw = pd.read_csv(RAW_CSV)
    feats = local_feature_table()
    print(f"Uploading raw: {len(raw)} rows | features: {len(feats)} rows x {feats.shape[1]} cols")
    upload_raw(fs, raw)
    upload_features(fs, feats)
    print("Done. Check Feature Store > Feature Groups in the Hopsworks UI.")