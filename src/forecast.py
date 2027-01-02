"""Forecasting: for every metric load the registry's best model and predict the next 24 hours.

The newest 24 hourly rows have no target yet. Row t gives the forecast for t+24h, so these 24 rows
cover the next 24 hours. If a model cannot be loaded, the metric falls back to the naive baseline
(and the row is marked status='fallback') so the pipeline never stops.

Usage: python forecast.py --source local      (or --source hopsworks)
"""
import argparse
import json
import warnings
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from features import METRICS, ROOT
from train import (MODELS_DIR, REG_TARGETS, LSTM_WINDOW, SARIMAX_ORDER, SARIMAX_SEASONAL,
                   SARIMAX_WINDOW, to_degrees, _clip)

warnings.filterwarnings("ignore")
HORIZON = 24
LOG_DIR = ROOT / "logs"
LEDGER = LOG_DIR / "forecast_ledger.csv"
LATEST = ROOT / "data" / "processed" / "latest_forecast.csv"
_cache = {}


# ----------------------------------------------------------------------------- data
def load_feature_table(source="local") -> pd.DataFrame:
    """All feature rows, oldest -> newest. The last 24 rows are the forecast-only rows (no targets)."""
    if source == "hopsworks":
        from hopsworks_utils import connect, read_features
        _, fs = connect()
        df = read_features(fs)
    else:
        p = ROOT / "data" / "processed"
        df = pd.concat([pd.read_csv(p / "training.csv", index_col=0, parse_dates=True),
                        pd.read_csv(p / "forecast_input.csv", index_col=0, parse_dates=True)])
        df = df.loc[~df.index.duplicated(keep="first")]
    return df.sort_index()


def load_registry():
    path = MODELS_DIR / "registry.json"
    return json.load(open(path)) if path.exists() else {}


# ----------------------------------------------------------------------------- per-family predictors
def _classical(run, key, t, df, pos):
    if (run, "classical") not in _cache:
        _cache[(run, "classical")] = joblib.load(MODELS_DIR / "runs" / run / "classical_models.pkl")
    b = _cache[(run, "classical")]
    rows = df.iloc[pos]
    y = b["models"][key][t].predict(rows[b["features"]])
    return _clip(t, y + (rows[t].values if key.endswith("_delta") else 0))


def _sarimax(run, t, df, pos):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    if (run, "sarimax") not in _cache:
        _cache[(run, "sarimax")] = json.load(open(MODELS_DIR / "runs" / run / "sarimax_params.json"))
    meta = _cache[(run, "sarimax")]
    y = df[t].values.astype(float)
    start = max(0, pos[0] + 1 - meta["window"])
    res = SARIMAX(y[start:pos[0] + 1], order=tuple(meta["order"]), seasonal_order=tuple(meta["seasonal_order"]),
                  enforce_stationarity=False, enforce_invertibility=False).smooth(np.array(meta["params"][t]))
    out = []
    for i, p in enumerate(pos):
        out.append(res.forecast(HORIZON)[-1])
        if i + 1 < len(pos):
            res = res.append(y[p + 1:pos[i + 1] + 1], refit=False)
    return _clip(t, np.array(out))


def _lstm(run, t, df, pos):
    if (run, "lstm") not in _cache:
        import tensorflow as tf
        d = MODELS_DIR / "runs" / run
        sc = joblib.load(d / "lstm_scalers.pkl")
        model = tf.keras.models.load_model(d / "lstm.keras")
        Xs = (df[sc["features"]].values.astype(np.float32) - sc["mu"]) / sc["sd"]
        W = np.stack([Xs[p - sc["window"] + 1:p + 1] for p in pos])
        cur = df[sc["targets"]].values[pos]
        pred = cur + model.predict(W, verbose=0) * sc["ysd"] + sc["ymu"]
        _cache[(run, "lstm")] = {tt: pred[:, i] for i, tt in enumerate(sc["targets"])}
    return _clip(t, _cache[(run, "lstm")][t])


def _reg_predict(run, key, t, df, pos):
    if key == "naive_24h":                       # registered when no model beats the baseline: value of 24 hours ago
        return _clip(t, df[t].values[pos])
    if key == "sarimax":
        return _sarimax(run, t, df, pos)
    if key == "lstm":
        return _lstm(run, t, df, pos)
    return _classical(run, key, t, df, pos)


def predict_metric(metric, entry, df, pos):
    run, key = entry["run"], entry["model"]
    if metric == "wind_direction":
        return to_degrees(_reg_predict(run, key, "wind_dir_sin", df, pos),
                          _reg_predict(run, key, "wind_dir_cos", df, pos))
    return _reg_predict(run, key, metric, df, pos)


def naive_metric(metric, df, pos):
    return df[metric].values[pos]


# ----------------------------------------------------------------------------- main API
def forecast(df: pd.DataFrame, registry=None, degraded_note=None) -> pd.DataFrame:
    """Return a long table: one row per (target_time, metric)."""
    registry = load_registry() if registry is None else registry
    n = len(df)
    if n < HORIZON + LSTM_WINDOW:
        raise ValueError(f"need at least {HORIZON + LSTM_WINDOW} feature rows, got {n}")
    tail = df.index[-(HORIZON + LSTM_WINDOW - 1):]
    if not (pd.Series(tail).diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("gap in the last 47 hourly feature rows (data outage): forecasting resumes when 47 continuous hours exist")
    pos = np.arange(n - HORIZON, n)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for m in METRICS:
        entry, status, note = registry.get(m), ("degraded" if degraded_note else "ok"), (degraded_note or "")
        try:
            if not entry:
                raise RuntimeError("no model in registry")
            values, model_name, run = predict_metric(m, entry, df, pos), entry["model"], entry["run"]
        except Exception as e:                      # fallback so the pipeline never stops
            values, model_name, run, status, note = naive_metric(m, df, pos), "naive_24h", None, "fallback", f"{(entry or {}).get('model')}@{(entry or {}).get('run')}: {type(e).__name__}: {e}"[:300]
            print(f"WARNING {m}: using naive fallback ({note})")
        for k, p in enumerate(pos):
            rows.append({"created_at": created, "observed_at": df.index[p], "target_time": df.index[p] + pd.Timedelta(hours=HORIZON),
                         "metric": m, "forecast": float(values[k]), "model": model_name, "run": run,
                         "status": status, "note": note})
    return pd.DataFrame(rows)


def save_forecast(fc: pd.DataFrame):
    LOG_DIR.mkdir(exist_ok=True)
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    fc.to_csv(LATEST, index=False)
    fc.to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)   # forecast ledger: every forecast is logged


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["local", "hopsworks"], default="local")
    a = ap.parse_args()
    data = load_feature_table(a.source)
    print(f"latest observation: {data.index[-1]} | rows: {len(data)}")
    out = forecast(data)
    save_forecast(out)
    pd.set_option("display.width", 200)
    wide = out.pivot(index="target_time", columns="metric", values="forecast")[METRICS]
    print(wide.round(2).iloc[[0, 5, 11, 17, 23]].to_string())
    print("\nmodels used:", out.drop_duplicates("metric").set_index("metric")["model"].to_dict())
    print(f"saved: {LATEST}")