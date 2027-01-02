"""Training pipeline: naive baseline + 3 model families.
  statistical : SARIMAX
  classical ML: Ridge, Random Forest (direct and 'delta' versions)
  deep learning: LSTM (TensorFlow)
Time-based split, RMSE / MAE / R2 for every metric, comparison with the naive 24h baseline,
and a registry that replaces the current model for a metric only when a new one scores better on validation.

Usage:  python train.py --source local
        python train.py --source hopsworks      (run where Hopsworks ports are open, e.g. Colab)
        python train.py --no-lstm --no-sarimax  (fast run, classical models only)
"""
import argparse
import json
import os
import warnings
from datetime import datetime, timezone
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
EVAL_STEP = 6               # evaluate every model on every 6th validation hour (same rows for all models)
SARIMAX_FIT_HOURS = 24 * 60 # SARIMAX is fitted on the last 60 days of the training period (speed)
SARIMAX_ORDER = (1, 0, 1)
SARIMAX_SEASONAL = (1, 1, 0, 24)
SARIMAX_WINDOW = 24 * 30    # at forecast time the saved parameters are applied to the last 30 days of data
LSTM_WINDOW = 24            # LSTM looks at the last 24 hours

# wind direction is an angle -> model its sin/cos, convert back to degrees afterwards
REG_TARGETS = [m for m in METRICS if m != "wind_direction"] + ["wind_dir_sin", "wind_dir_cos"]
CLIP = {"aqi": (0, 500), "precipitation": (0, None), "rain_prob": (0, 100), "humidity": (0, 100),
        "uv_index": (0, None), "wind_speed": (0, None), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1)}
LSTM_FEATURES = REG_TARGETS + ["pm25", "hour_sin", "hour_cos"]


# ----------------------------------------------------------------------------- data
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
    df = df.dropna(subset=[f"target_{t}" for t in REG_TARGETS])   # newest 24h (no targets) = forecasting only
    if not (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        print("WARNING: gaps in the hourly index; LSTM/SARIMAX windows may be slightly off")
    return df


def feature_columns(df):
    return [c for c in df.columns if not c.startswith("target_")]


def to_degrees(sin, cos):
    return (np.degrees(np.arctan2(sin, cos)) + 360) % 360


def _clip(t, y):
    lo, hi = CLIP.get(t, (None, None))
    return np.clip(y, lo, hi)


# ----------------------------------------------------------------------------- metrics
def metrics_for(metric, y_true, y_pred):
    """For wind_direction: errors are circular (350 deg vs 10 deg = 20 deg off)."""
    if metric == "wind_direction":
        d = (y_pred - y_true + 180) % 360 - 180
        return {"rmse": float(np.sqrt(np.mean(d ** 2))), "mae": float(np.mean(np.abs(d))), "r2": np.nan}
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)), "r2": float(r2_score(y_true, y_pred))}


def evaluate(preds, val):
    """preds: {reg_target: array aligned with val}. Returns {metric: {rmse, mae, r2}}."""
    out = {}
    for m in METRICS:
        if m == "wind_direction":
            deg = to_degrees(preds["wind_dir_sin"], preds["wind_dir_cos"])
            r = metrics_for(m, val["target_wind_direction"].values, deg)
            r["r2"] = float(np.mean([r2_score(val[f"target_{c}"], preds[c]) for c in ("wind_dir_sin", "wind_dir_cos")]))
        else:
            r = metrics_for(m, val[f"target_{m}"].values, preds[m])
        out[m] = r
    return out


# ----------------------------------------------------------------------------- models
def predict_naive(val):
    """Naive baseline: the value from 24h before the target time = the current value (row time t)."""
    return {t: val[t].values for t in REG_TARGETS}


def make_model(name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=int(os.getenv("RF_TREES", "200")), min_samples_leaf=3, n_jobs=-1, random_state=42)
    raise ValueError(name)


def run_classical(train, val, feats):
    """'direct' predicts the future value; 'delta' predicts the change vs the current value."""
    fitted, results, preds_all = {}, {}, {}
    for base in ("ridge", "random_forest"):
        for delta in (False, True):
            key = base + ("_delta" if delta else "")
            fitted[key], preds = {}, {}
            for t in REG_TARGETS:
                y = train[f"target_{t}"] - (train[t] if delta else 0)
                model = make_model(base).fit(train[feats], y)
                fitted[key][t] = model
                preds[t] = _clip(t, model.predict(val[feats]) + (val[t].values if delta else 0))
            results[key], preds_all[key] = evaluate(preds, val), preds
            print(f"trained {key}")
    return fitted, results


def run_sarimax(df, cut, origins, run_dir):
    """Statistical model. One SARIMAX per series, daily seasonality (24h).
    For each evaluation hour t the model state is advanced to t (no refit) and forecasts t+24.
    The fitted parameters are saved as JSON; forecast.py re-applies them to the latest data."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    train_end = cut - PURGE_HOURS
    preds, params = {}, {}
    for t in REG_TARGETS:
        y = df[t].values.astype(float)
        res = SARIMAX(y[max(0, train_end - SARIMAX_FIT_HOURS):train_end], order=SARIMAX_ORDER,
                      seasonal_order=SARIMAX_SEASONAL, enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=60)
        params[t] = [float(p) for p in res.params]
        done, out = train_end, []
        for o in origins:
            if o + 1 > done:
                res = res.append(y[done:o + 1], refit=False)
                done = o + 1
            out.append(res.forecast(24)[-1])
        preds[t] = _clip(t, np.array(out))
        print(f"  sarimax fitted: {t}")
    json.dump({"order": list(SARIMAX_ORDER), "seasonal_order": list(SARIMAX_SEASONAL),
               "window": SARIMAX_WINDOW, "params": params}, open(run_dir / "sarimax_params.json", "w"))
    return preds


def run_lstm(df, cut, origins, run_dir):
    """Deep learning model. Input: last 24h of LSTM_FEATURES. Output: change vs current value for all targets."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    train_end = cut - PURGE_HOURS
    X = df[LSTM_FEATURES].values.astype(np.float32)
    cur = df[REG_TARGETS].values.astype(np.float32)
    Y = (df[[f"target_{t}" for t in REG_TARGETS]].values - cur).astype(np.float32)

    mu, sd = X[:train_end].mean(0), X[:train_end].std(0) + 1e-6
    ymu, ysd = Y[:train_end].mean(0), Y[:train_end].std(0) + 1e-6
    Xs, Ys = (X - mu) / sd, (Y - ymu) / ysd

    def windows(positions):
        return np.stack([Xs[p - LSTM_WINDOW + 1:p + 1] for p in positions])

    tr_pos = np.arange(LSTM_WINDOW - 1, train_end)
    split = int(len(tr_pos) * 0.9)                      # last 10% of training (in time) for early stopping
    model = tf.keras.Sequential([
        tf.keras.layers.Input((LSTM_WINDOW, len(LSTM_FEATURES))),
        tf.keras.layers.LSTM(64), tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(len(REG_TARGETS))])
    model.compile(optimizer="adam", loss="mse")
    model.fit(windows(tr_pos[:split]), Ys[tr_pos[:split]], epochs=40, batch_size=64, verbose=0,
              validation_data=(windows(tr_pos[split:]), Ys[tr_pos[split:]]),
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    delta_hat = model.predict(windows(origins), verbose=0) * ysd + ymu
    pred = cur[origins] + delta_hat
    model.save(run_dir / "lstm.keras")
    joblib.dump({"features": LSTM_FEATURES, "targets": REG_TARGETS, "mu": mu, "sd": sd, "ymu": ymu, "ysd": ysd,
                 "window": LSTM_WINDOW}, run_dir / "lstm_scalers.pkl")
    print("  lstm trained")
    return {t: _clip(t, pred[:, i]) for i, t in enumerate(REG_TARGETS)}


# ----------------------------------------------------------------------------- registry
def update_registry(candidates, naive_rmse, run_id):
    """Replace the current model of a metric ONLY if the new one is better. 'Better' = lower RMSE / naive RMSE,
    because absolute RMSE depends on the validation period. 'naive_24h' is registered when no model beats the baseline."""
    path = MODELS_DIR / "registry.json"
    reg = json.load(open(path)) if path.exists() else {}
    for m, (key, rmse) in candidates.items():
        new = {"model": key, "rmse": round(float(rmse), 4), "naive_rmse": round(float(naive_rmse[m]), 4), "run": run_id}
        new_skill = 1.0 if key == "naive_24h" else (new["rmse"] / new["naive_rmse"] if new["naive_rmse"] else float("inf"))
        old = reg.get(m)
        old_skill = (old["rmse"] / old["naive_rmse"] if old.get("naive_rmse") else old["rmse"]) if old else None
        note = " [no model beat the naive baseline on this validation window]" if key == "naive_24h" else ""
        if old is None:
            reg[m] = new; print(f"  {m:15s} registered   -> {key} (rmse/naive {new_skill:.3f}){note}")
        elif new_skill < old_skill:
            reg[m] = new; print(f"  {m:15s} REPLACED     {old['model']} ({old_skill:.3f}) -> {key} ({new_skill:.3f})")
        else:
            print(f"  {m:15s} kept         {old['model']} ({old_skill:.3f}); new {key} ({new_skill:.3f}) not better{note}")
    json.dump(reg, open(path, "w"), indent=2)


# ----------------------------------------------------------------------------- main
def main(source, use_sarimax, use_lstm):
    df = load_data(source)
    feats = feature_columns(df)
    n = len(df)
    cut = int(n * (1 - VAL_FRACTION))
    origins = np.arange(cut, n, EVAL_STEP)
    train, val = df.iloc[: cut - PURGE_HOURS], df.iloc[origins]
    print(f"rows: {n} | train: {len(train)} ({train.index.min():%Y-%m-%d} -> {train.index.max():%Y-%m-%d}) "
          f"| validation: {n - cut} h ({df.index[cut]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}), "
          f"evaluated on every {EVAL_STEP}th hour = {len(val)} rows | features: {len(feats)}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = MODELS_DIR / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    results = {"naive_24h": evaluate(predict_naive(val), val)}
    fitted, classical = run_classical(train, val, feats)
    results.update(classical)
    joblib.dump({"features": feats, "models": fitted}, run_dir / "classical_models.pkl")

    if use_sarimax:
        print("training SARIMAX (a few minutes)...")
        results["sarimax"] = evaluate(run_sarimax(df, cut, origins, run_dir), val)
    if use_lstm:
        try:
            print("training LSTM...")
            results["lstm"] = evaluate(run_lstm(df, cut, origins, run_dir), val)
        except ImportError:
            print("TensorFlow not installed here -> LSTM skipped (run in Colab / GitHub Actions)")

    table = pd.DataFrame([{"metric": m, "model": mdl, **res[m]} for mdl, res in results.items() for m in METRICS])
    rmse = table.pivot(index="metric", columns="model", values="rmse").loc[METRICS]
    cols = ["naive_24h"] + [c for c in rmse.columns if c != "naive_24h"]
    pd.set_option("display.width", 220)
    print("\nValidation RMSE (lower is better; wind_direction in degrees, circular):")
    print(rmse[cols].round(3).to_string())

    models_only = rmse.drop(columns="naive_24h")
    best = models_only.idxmin(axis=1)
    best_rmse = models_only.min(axis=1)
    worse = best_rmse >= rmse["naive_24h"]                 # nothing beat the naive baseline on this validation window
    best[worse], best_rmse[worse] = "naive_24h", rmse["naive_24h"][worse]
    gain = ((1 - best_rmse / rmse["naive_24h"]) * 100).replace([np.inf, -np.inf], np.nan)
    print("\nBest model per metric and improvement over the naive baseline:")
    print(pd.DataFrame({"best": best, "rmse": best_rmse.round(3), "improvement_vs_naive_%": gain.round(1)}).to_string())

    MODELS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(run_dir / "validation_metrics.csv", index=False)
    table.round(4).to_csv(MODELS_DIR / "validation_metrics.csv", index=False)
    print("\nRegistry update (replace only if better on validation):")
    update_registry({m: (best[m], best_rmse[m]) for m in METRICS}, rmse["naive_24h"], run_id)
    print(f"\nSaved run: {run_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["local", "hopsworks"], default="local")
    ap.add_argument("--no-sarimax", action="store_true")
    ap.add_argument("--no-lstm", action="store_true")
    a = ap.parse_args()
    main(a.source, not a.no_sarimax, not a.no_lstm)