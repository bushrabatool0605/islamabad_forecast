"""Drift Agent: checks DATA drift and MODEL drift, logs every check and every drift event,
alerts the team and requests an extra training run when a threshold is crossed.

DATA drift  : live features (last 7 days) vs training features, PSI per metric. Threshold 0.25, and the live mean must
              also have moved by more than 1 reference standard deviation (PSI alone flags normal year-to-year
              weather differences, because hourly data is strongly autocorrelated).
              Reference = training data from the same season last year (+-15 days), so the normal
              autumn->winter change is not reported as drift; falls back to all older data if less than a year exists.
MODEL drift : recent forecast error (last 7 days of matured forecasts in the Forecast Ledger) vs the usual
              validation error stored in the registry. Score = recent RMSE / validation RMSE. Threshold 1.5.

Run:  python -m agents.drift_agent     (from the src folder)
"""
import json
import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
from features import METRICS, ROOT

LOG_DIR = ROOT / "logs"
CHECK_LOG = LOG_DIR / "drift_checks.csv"      # every score, every run (for the dashboard charts)
EVENT_LOG = LOG_DIR / "drift_log.csv"         # only threshold crossings: time, metric, type, score, threshold, action
NOTIFY_LOG = LOG_DIR / "team_notifications.csv"
RETRAIN_REQUEST = LOG_DIR / "retrain_request.json"

PSI_THRESHOLD = 0.25
SHIFT_STD_THRESHOLD = 1.0         # data drift also needs |live mean - reference mean| > 1 reference std
ERROR_RATIO_THRESHOLD = 1.5
CURRENT_HOURS = 24 * 7
SEASON_HALF_WINDOW = timedelta(days=15)
MIN_REFERENCE_ROWS = 200
FALLBACK_GAP_HOURS = 24 * 30        # fallback reference = everything older than the last 30 days
MIN_MODEL_ROWS = 24
COOLDOWN_HOURS = 24                 # do not request another training run within 24h of the last one


# ----------------------------------------------------------------------------- scores
def psi(ref, cur, bins=10):
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate shift, >0.25 significant shift."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 50 or len(cur) < 24:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                   # (almost) constant reference
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def reference_window(df: pd.DataFrame):
    """Training features from the same season one year ago (seasonally fair comparison)."""
    end = df.index[-1]
    start = end - timedelta(hours=CURRENT_HOURS)
    center = start + (end - start) / 2 - timedelta(days=365)
    ref = df[(df.index >= center - SEASON_HALF_WINDOW) & (df.index <= center + SEASON_HALF_WINDOW)]
    if len(ref) >= MIN_REFERENCE_ROWS:
        return ref, "same_season_last_year"
    return df.iloc[: max(0, len(df) - FALLBACK_GAP_HOURS)], "all_older_data"


def shift_in_std(ref: pd.DataFrame, cur: pd.DataFrame, metric: str) -> float:
    """How far the live mean moved from the reference mean, in reference standard deviations.
    Wind direction is an angle, so its sin/cos components are used instead."""
    cols = ["wind_dir_sin", "wind_dir_cos"] if metric == "wind_direction" else [metric]
    shifts = []
    for c in cols:
        sd = ref[c].std()
        shifts.append(abs(cur[c].mean() - ref[c].mean()) / sd if sd and not np.isnan(sd) else 0.0)
    return float(max(shifts))


def data_drift(df: pd.DataFrame):
    cur = df.iloc[-CURRENT_HOURS:]
    ref, kind = reference_window(df)
    return [{"metric": m, "drift_type": "data", "score": psi(ref[m], cur[m]), "threshold": PSI_THRESHOLD,
             "shift_std": round(shift_in_std(ref, cur, m), 3), "reference": kind} for m in METRICS]


def _rmse(metric, err):
    if metric == "wind_direction":
        err = (err + 180) % 360 - 180                    # circular error
    return float(np.sqrt(np.mean(err ** 2)))


def model_drift(df: pd.DataFrame, ledger: pd.DataFrame, registry: dict):
    out = []
    if ledger is None or ledger.empty:
        return [{"metric": m, "drift_type": "model", "score": np.nan, "threshold": ERROR_RATIO_THRESHOLD} for m in METRICS]
    led = ledger.copy()
    led["target_time"] = pd.to_datetime(led["target_time"], utc=True, format="mixed")     # ledger rows come in several ISO styles
    led["observed_at"] = pd.to_datetime(led["observed_at"], utc=True, format="mixed")
    if "status" in led:
        led = led[led["status"] == "ok"]
    led = led.drop_duplicates(["metric", "observed_at", "target_time"], keep="last")
    last = df.index[-1]
    led = led[(led["target_time"] <= last) & (led["target_time"] > last - timedelta(hours=CURRENT_HOURS))]
    for m in METRICS:
        x = led[led["metric"] == m]
        score = np.nan
        if len(x) >= MIN_MODEL_ROWS and m in registry:
            actual = df[m].reindex(x["target_time"]).values
            ok = ~np.isnan(actual)
            if ok.sum() >= MIN_MODEL_ROWS:
                score = _rmse(m, x["forecast"].values[ok] - actual[ok]) / max(registry[m]["rmse"], 1e-9)
        out.append({"metric": m, "drift_type": "model", "score": score, "threshold": ERROR_RATIO_THRESHOLD})
    return out


# ----------------------------------------------------------------------------- actions
def _append(path, rows):
    LOG_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def notify_team(events, action):
    lines = [f"- {e['drift_type']} drift on {e['metric']}: score {e['score']:.2f} (threshold {e['threshold']})" for e in events]
    msg = "Islamabad forecast: drift detected\n" + "\n".join(lines) + f"\nAction: {action}"
    status = "logged"
    url = os.getenv("TEAM_WEBHOOK_URL")                  # optional Slack / Discord webhook
    if url:
        try:
            r = requests.post(url, json={"text": msg, "content": msg}, timeout=15)
            status = "sent" if r.status_code < 300 else f"webhook_http_{r.status_code}"
        except Exception as e:
            status = f"webhook_failed: {type(e).__name__}"
    _append(NOTIFY_LOG, [{"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "message": msg, "status": status}])
    return status


def _recently_requested(now):
    if not EVENT_LOG.exists():
        return False
    ev = pd.read_csv(EVENT_LOG)
    ev = ev[ev["action"] == "retrain_requested"]
    if ev.empty:
        return False
    return now - pd.to_datetime(ev["timestamp"].iloc[-1], utc=True) < timedelta(hours=COOLDOWN_HOURS)


def run_drift_agent(df: pd.DataFrame, ledger: pd.DataFrame | None, registry: dict, now=None):
    now = now or datetime.now(timezone.utc)
    stamp = now.isoformat(timespec="seconds")
    results = data_drift(df) + model_drift(df, ledger, registry)
    for r in results:
        crossed = bool(not np.isnan(r["score"]) and r["score"] > r["threshold"])
        if r["drift_type"] == "data":                     # PSI must be confirmed by a real shift of the mean
            crossed = crossed and r["shift_std"] > SHIFT_STD_THRESHOLD
        r["timestamp"], r["drifted"] = stamp, crossed
    _append(CHECK_LOG, results)
    events = [r for r in results if r["drifted"]]
    action = "none"
    if events:
        if _recently_requested(now):
            action = "retrain_skipped_cooldown"
        else:
            action = "retrain_requested"
            json.dump({"requested_at": stamp, "reasons": [{k: e[k] for k in ("metric", "drift_type", "score", "threshold")} for e in events]},
                      open(RETRAIN_REQUEST, "w"), indent=1, default=float)
        notify_status = notify_team(events, action)
        _append(EVENT_LOG, [{"timestamp": stamp, "metric": e["metric"], "drift_type": e["drift_type"], "score": round(e["score"], 4),
                             "threshold": e["threshold"], "shift_std": e.get("shift_std", ""), "action": action, "notification": notify_status} for e in events])
    return {"checked_at": stamp, "results": results, "events": events, "action": action}


if __name__ == "__main__":
    from dotenv import load_dotenv
    from forecast import load_feature_table, load_registry, LEDGER
    load_dotenv()
    data = load_feature_table("local")
    led = pd.read_csv(LEDGER) if LEDGER.exists() else None
    res = run_drift_agent(data, led, load_registry())
    show = pd.DataFrame(res["results"])[["drift_type", "metric", "score", "threshold", "drifted"]]
    pd.set_option("display.width", 160)
    print(show.round(3).to_string(index=False))
    print(f"\nevents: {len(res['events'])} | action: {res['action']}")