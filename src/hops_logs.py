"""Logs <-> Hopsworks Feature Store.
GitHub Actions starts every hour with an empty disk, so:
  pull_state() : before the agents run, restore what they need (recent Forecast Ledger for model drift,
                 recent drift events for the retrain cooldown, the agent state of the last run);
  push_new()   : after the run, store every NEW log row in the Feature Store.

Feature groups:  forecast_ledger  (one row per forecast: time, metric, forecast, model, status ...)
                 pipeline_logs    (everything else, one row per log line: log_type + JSON payload;
                                   agent_calls, failure_log, drift_log, drift_checks, agent_decisions,
                                   alerts, reports, team_notifications, ledger_state)
Both use a hash key, so storing the same row twice never creates a duplicate.
"""
import hashlib
import json
from datetime import datetime, timezone, timedelta
import pandas as pd
from features import ROOT

LOG_DIR = ROOT / "logs"
LEDGER_FG, LOGS_FG = "forecast_ledger", "pipeline_logs"
from hopsworks_utils import WRITE_MODE, fg_options, ts_to_store, ts_from_store, ts_filter_value
VERSION = 4 if WRITE_MODE == "stream" else 1
LEDGER_FILE = LOG_DIR / "forecast_ledger.csv"
STATE_FILE = LOG_DIR / "ledger_state.json"
LOG_FILES = {t: LOG_DIR / f"{t}.csv" for t in
             ["agent_calls", "failure_log", "drift_log", "drift_checks", "agent_decisions", "alerts", "reports", "team_notifications"]}
LEDGER_COLS = ["created_at", "observed_at", "target_time", "metric", "forecast", "model", "run", "status", "note"]
LEDGER_DAYS, DRIFT_LOG_DAYS = 8, 3
# Hopsworks fixes the maximum length of every string column (online varchar) at the FIRST insert and later raises
# "String length exceeded" when a log line is longer (LLM prompts/responses differ in length every hour).
# These groups are offline only, so that online limit is irrelevant and the check is switched off.
NO_ONLINE_LIMITS = {"online_schema_validation": False}
MAX_TEXT = 60000


def _naive_utc(s):
    return pd.to_datetime(s, utc=True).dt.tz_localize(None)


def _key(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()


# ----------------------------------------------------------------------------- conversions
def ledger_to_hops(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(["created_at", "metric", "target_time"])
    out = pd.DataFrame({
        "key": [_key(a, b, c) for a, b, c in zip(df["created_at"], df["metric"], df["target_time"])],
        "ts": ts_to_store(_naive_utc(df["created_at"])), "observed_at": _naive_utc(df["observed_at"]),
        "target_time": _naive_utc(df["target_time"]), "metric": df["metric"].astype(str),
        "forecast": pd.to_numeric(df["forecast"], errors="coerce").astype("float64"),
        "model": df["model"].fillna("").astype(str), "run": df["run"].fillna("").astype(str),
        "status": df["status"].fillna("").astype(str), "note": df["note"].fillna("").astype(str)})
    return out


def ledger_from_hops(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"created_at": ts_from_store(df["ts"]), "observed_at": df["observed_at"], "target_time": df["target_time"],
                        "metric": df["metric"], "forecast": df["forecast"], "model": df["model"], "run": df["run"],
                        "status": df["status"], "note": df["note"]})
    for c in ("created_at", "observed_at", "target_time"):
        out[c] = pd.to_datetime(out[c], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    return out.sort_values("created_at")


def logs_to_hops(rows) -> pd.DataFrame:
    """rows: list of (log_type, record dict)."""
    out, now = [], pd.Timestamp.now(tz="UTC")
    for log_type, rec in rows:
        rec = {k: (None if (isinstance(v, float) and pd.isna(v)) else v) for k, v in rec.items()}
        ts = pd.to_datetime(rec.get("timestamp") or rec.get("created_at") or rec.get("checked_at") or now, utc=True, errors="coerce")
        ts = (now if pd.isna(ts) else ts).tz_convert("UTC").tz_localize(None)
        rec = {k: (v[:MAX_TEXT] + "...[cut]" if isinstance(v, str) and len(v) > MAX_TEXT else v) for k, v in rec.items()}
        payload = json.dumps(rec, default=str, sort_keys=True)
        out.append({"log_id": _key(log_type, payload), "ts": ts, "log_type": log_type, "payload": payload})
    df = pd.DataFrame(out, columns=["log_id", "ts", "log_type", "payload"]).drop_duplicates("log_id")   # no duplicate keys in one batch
    df["ts"] = ts_to_store(df["ts"])
    return df


# ----------------------------------------------------------------------------- stores
class HopsLogStore:
    def __init__(self, fs):
        self.fs = fs

    def _fg(self, name, desc, pk):
        # offline only: logs are read by the dashboard and by the next hourly run, never from the online store
        return self.fs.get_or_create_feature_group(name=name, version=VERSION, description=desc, primary_key=[pk],
                                                   event_time="ts", online_enabled=False, **fg_options())

    def _read(self, fg, since):
        try:
            ts_feature = fg.get_feature("ts")
            if ts_feature is None:                           # group has no schema yet (nothing stored so far)
                return pd.DataFrame(columns=["ts"])
            return fg.select_all().filter(ts_feature >= ts_filter_value(since)).read()
        except Exception:                                   # filter syntax differs between versions: read all, filter here
            try:
                df = fg.read()
            except Exception:
                return pd.DataFrame(columns=["ts"])          # nothing readable yet
            if df is None or len(df) == 0:
                return pd.DataFrame(columns=["ts"])
            return df[ts_from_store(df["ts"]).dt.tz_localize(None) >= since]

    def read_ledger(self, since):
        return self._read(self._fg(LEDGER_FG, "Forecast Ledger: every forecast of every run", "key"), since)

    def read_logs(self, since):
        return self._read(self._fg(LOGS_FG, "Agent and pipeline logs (JSON payload per log_type)", "log_id"), since)

    def write_ledger(self, df):
        self._fg(LEDGER_FG, "Forecast Ledger: every forecast of every run", "key").insert(df, write_options={"wait_for_job": False}, validation_options=NO_ONLINE_LIMITS)

    def write_logs(self, df):
        self._fg(LOGS_FG, "Agent and pipeline logs (JSON payload per log_type)", "log_id").insert(df, write_options={"wait_for_job": False}, validation_options=NO_ONLINE_LIMITS)


class MemoryLogStore:
    """Same interface, kept in memory (tests)."""
    def __init__(self):
        self.ledger, self.logs = pd.DataFrame(), pd.DataFrame()

    def read_ledger(self, since):
        return self.ledger[ts_from_store(self.ledger["ts"]).dt.tz_localize(None) >= since] if len(self.ledger) else self.ledger

    def read_logs(self, since):
        return self.logs[ts_from_store(self.logs["ts"]).dt.tz_localize(None) >= since] if len(self.logs) else self.logs

    def write_ledger(self, df):
        self.ledger = pd.concat([self.ledger, df]).drop_duplicates("key", keep="last")

    def write_logs(self, df):
        self.logs = pd.concat([self.logs, df]).drop_duplicates("log_id", keep="last")


# ----------------------------------------------------------------------------- pull / push
def _naive(now):
    return pd.Timestamp(now).tz_convert("UTC").tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now)


def pull_state(store, now) -> dict:
    """Restore the recent past into local files. Returns row counts so push_new() only sends NEW rows."""
    LOG_DIR.mkdir(exist_ok=True)
    now = _naive(now)
    baseline = {}
    led = store.read_ledger(now - timedelta(days=LEDGER_DAYS))
    if len(led):
        ledger_from_hops(led).to_csv(LEDGER_FILE, index=False)
    baseline["ledger"] = len(led)
    logs = store.read_logs(now - timedelta(days=DRIFT_LOG_DAYS))
    if len(logs):
        for log_type, grp in logs.groupby("log_type"):
            recs = [json.loads(p) for p in grp.sort_values("ts")["payload"]]   # sorted by time (bigint or datetime)
            if log_type == "drift_log":                       # needed for the retrain cooldown
                pd.DataFrame(recs).to_csv(LOG_FILES["drift_log"], index=False)
                baseline["drift_log"] = len(recs)
            elif log_type == "ledger_state":
                json.dump(recs[-1], open(STATE_FILE, "w"))
    return baseline


def push_new(store, baseline: dict):
    """Send only the rows created during this run."""
    n = int(baseline.get("ledger", 0))
    if LEDGER_FILE.exists():
        led = pd.read_csv(LEDGER_FILE)
        new = led.iloc[n:]
        if len(new):
            store.write_ledger(ledger_to_hops(new))
        print(f"  forecast_ledger: {len(new)} new rows")
    rows = []
    for log_type, path in LOG_FILES.items():
        if path.exists():
            df = pd.read_csv(path).iloc[int(baseline.get(log_type, 0)):]
            rows += [(log_type, r) for r in df.to_dict("records")]
    if STATE_FILE.exists():
        st = json.load(open(STATE_FILE))
        st["timestamp"] = st.get("last_run_at")
        rows.append(("ledger_state", st))
    if rows:
        store.write_logs(logs_to_hops(rows))
    print(f"  pipeline_logs: {len(rows)} new rows ({pd.Series([r[0] for r in rows]).value_counts().to_dict() if rows else {}})")