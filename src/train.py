"""Training pipeline, part 1: naive baseline + Ridge + RandomForest (direct and delta versions).
Time-based split, metrics (RMSE / MAE / R2) for every metric, comparison against the naive 24h baseline.
Usage:  python train.py --source local        (reads data/processed/training.csv)
        python train.py --source hopsworks    (reads the feature group; run where Hopsworks ports are open, e.g. Colab)
"""
import argparse
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import METRICS, ROOT

warnings.filterwarnings("ignore")
MODELS_DIR = ROOT / "models"
VAL_FRACTION = 0.2          # last 20% of time = validation
PURGE_HOURS = 24            # gap so train targets never overlap the validation period

# wind direction is an angle -> model its sin/cos, convert back to degrees afterwards
REG_TARGETS = [m for m in METRICS if m != "wind_direction"] + ["wind_dir_sin", "wind_dir_cos"]
CLIP = {"aqi": (0, 500), "precipitation": (0, None), "rain_prob": (0, 100), "humidity": (0, 100),
        "uv_index": (0, None), "wind_speed": (0, None), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1)}


def load_data(source: str) -> pd.DataFrame:
    if source == "hopsworks":
        from hopsworks_utils import connect, read_features
        _, fs = connect()
        df = read_features(fs)
    else:
        df = pd.read_csv(ROOT / "data" / "processed" / "training.csv", index_col=0, parse_dates=True)
    df = df.sort_index()
    rad = np.deg2rad(df["target_wind_direction"])
    df["target_wind_dir_sin"], df["target_wind_dir_cos"] = np.sin(rad), np.cos(rad)
    need = [f"target_{t}" for t in REG_TARGETS]
    return df.dropna(subset=need)            # newest 24h (no targets) are for forecasting only


def feature_columns(df):
    return [c for c in df.columns if not c.startswith("target_")]


def time_split(df):
    n = len(df)
    cut = int(n * (1 - VAL_FRACTION))
    return df.iloc[: cut - PURGE_HOURS], df.iloc[cut:]


def to_degrees(sin, cos):
    return (np.degrees(np.arctan2(sin, cos)) + 360) % 360


def _clip(t, y):
    lo, hi = CLIP.get(t, (None, None))
    return np.clip(y, lo, hi)


def metrics_for(metric, y_true, y_pred):
    """For wind_direction: errors are circular (350 deg vs 10 deg = 20 deg off)."""
    if metric == "wind_direction":
        d = (y_pred - y_true + 180) % 360 - 180
        return {"rmse": float(np.sqrt(np.mean(d ** 2))), "mae": float(np.mean(np.abs(d))), "r2": np.nan}
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)), "r2": float(r2_score(y_true, y_pred))}


def make_model(name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42)
    raise ValueError(name)


def predict_naive(val):
    """Naive baseline: the value from 24h before the target time = the current value (row time t)."""
    return {t: val[t].values for t in REG_TARGETS}


def evaluate(preds, val):
    """preds: {reg_target: array}. Returns {metric: {rmse, mae, r2}} on the 8 reported metrics."""
    out = {}
    for m in METRICS:
        if m == "wind_direction":
            deg_pred = to_degrees(preds["wind_dir_sin"], preds["wind_dir_cos"])
            r = metrics_for(m, val["target_wind_direction"].values, deg_pred)
            r["r2"] = float(np.mean([r2_score(val[f"target_{c}"], preds[c]) for c in ("wind_dir_sin", "wind_dir_cos")]))
        else:
            r = metrics_for(m, val[f"target_{m}"].values, preds[m])
        out[m] = r
    return out


def main(source):
    df = load_data(source)
    feats = feature_columns(df)
    train, val = time_split(df)
    print(f"rows: {len(df)} | train: {len(train)} ({train.index.min():%Y-%m-%d} -> {train.index.max():%Y-%m-%d}) "
          f"| validation: {len(val)} ({val.index.min():%Y-%m-%d} -> {val.index.max():%Y-%m-%d}) | features: {len(feats)}")

    results = {"naive_24h": evaluate(predict_naive(val), val)}
    fitted = {}
    # "direct": predict the future value.  "delta": predict the CHANGE vs the current value
    # (future = current + predicted change). Delta models cope much better with trends / level shifts.
    for base in ("ridge", "random_forest"):
        for delta in (False, True):
            key = base + ("_delta" if delta else "")
            fitted[key], preds = {}, {}
            for t in REG_TARGETS:
                y = train[f"target_{t}"] - (train[t] if delta else 0)
                model = make_model(base).fit(train[feats], y)
                fitted[key][t] = model
                preds[t] = _clip(t, model.predict(val[feats]) + (val[t].values if delta else 0))
            results[key] = evaluate(preds, val)
            print(f"trained {key}")

    rows = [{"metric": m, "model": mdl, **res[m]} for mdl, res in results.items() for m in METRICS]
    table = pd.DataFrame(rows)
    rmse = table.pivot(index="metric", columns="model", values="rmse").loc[METRICS]
    pd.set_option("display.width", 200)
    print("\nValidation RMSE (lower is better; wind_direction in degrees, circular):")
    print(rmse.round(3).to_string())
    best = rmse.idxmin(axis=1)
    gain = ((1 - rmse.min(axis=1) / rmse["naive_24h"]) * 100).replace([np.inf, -np.inf], np.nan)
    print("\nBest model per metric and improvement over naive baseline:")
    print(pd.DataFrame({"best": best, "improvement_vs_naive_%": gain.round(1)}).to_string())

    MODELS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(MODELS_DIR / "validation_metrics.csv", index=False)
    joblib.dump({"features": feats, "models": fitted}, MODELS_DIR / "classical_models.pkl")
    json.dump(best.to_dict(), open(MODELS_DIR / "best_classical.json", "w"), indent=2)
    print(f"\nSaved: {MODELS_DIR / 'validation_metrics.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["local", "hopsworks"], default="local")
    main(ap.parse_args().source)