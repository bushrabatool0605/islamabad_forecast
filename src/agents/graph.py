"""LangGraph graph: Forecast Agent -> Alert Agent -> (Weather Report Agent) -> Drift Agent.

Shared state: the graph state holds the forecast, alerts, report and drift results, and a small
'ledger state' (logs/ledger_state.json) is saved between runs next to the Forecast Ledger
(logs/forecast_ledger.csv) so agents know what happened last time (last report, known alerts).

The Weather Report Agent runs once a day and whenever a NEW or escalated alert appears.
Every agent decision is logged in logs/agent_decisions.csv. A crash inside one agent never stops the graph.

Run:  python -m agents.graph --source local        (from the src folder)
"""
import argparse
import json
import traceback
from datetime import datetime, timezone, timedelta
from typing import Any, TypedDict
import pandas as pd
from langgraph.graph import StateGraph, START, END
from features import ROOT
import forecast as fc_mod
from agents.alert_agent import run_alert_agent
from agents.report_agent import run_report_agent
from agents.drift_agent import run_drift_agent

LOG_DIR = ROOT / "logs"
DECISION_LOG = LOG_DIR / "agent_decisions.csv"
STATE_FILE = LOG_DIR / "ledger_state.json"
REPORT_EVERY = timedelta(hours=24)
STALE_AFTER = timedelta(hours=3)


class State(TypedDict, total=False):
    source: str
    run_id: str
    now: str
    force_report: bool
    degraded_note: str
    features: Any            # DataFrame, oldest -> newest
    forecast: Any            # long DataFrame (target_time, metric, forecast, model, ...)
    alerts: list
    report: dict
    drift: dict
    ledger_state: dict
    errors: list


# ----------------------------------------------------------------------------- helpers
def log_decision(state, agent, decision, details=""):
    LOG_DIR.mkdir(exist_ok=True)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": state["run_id"],
           "agent": agent, "decision": decision, "details": str(details)[:500]}
    pd.DataFrame([row]).to_csv(DECISION_LOG, mode="a", header=not DECISION_LOG.exists(), index=False)
    print(f"[{agent}] {decision} {details}")


def load_ledger_state():
    return json.load(open(STATE_FILE)) if STATE_FILE.exists() else {}


def save_ledger_state(s):
    LOG_DIR.mkdir(exist_ok=True)
    json.dump(s, open(STATE_FILE, "w"), indent=1)


def alert_signature(alerts):
    return sorted(f"{a['rule']}:{a['level']}" for a in alerts)


def report_reason(state):
    """Pure function: why (or why not) the report agent should run. Returns 'daily', 'new_alert', 'forced' or None."""
    ls = state.get("ledger_state", {})
    if state.get("force_report"):
        return "forced"
    known = set(ls.get("alert_signature", []))
    if any(sig not in known for sig in alert_signature(state.get("alerts", []))):
        return "new_alert"
    last = ls.get("last_report_at")
    now = pd.Timestamp(state["now"])
    if not last or now - pd.Timestamp(last) >= REPORT_EVERY:
        return "daily"
    return None


def _safe(agent):
    """Decorator: an exception in one agent is logged and the graph continues."""
    def wrap(fn):
        def inner(state):
            try:
                return fn(state)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                log_decision(state, agent, "agent_crashed", err)
                with open(LOG_DIR / "node_errors.log", "a", encoding="utf-8") as f:
                    f.write(f"{datetime.now(timezone.utc).isoformat()} {agent}\n{traceback.format_exc()}\n")
                return {"errors": state.get("errors", []) + [f"{agent}: {err}"]}
        return inner
    return wrap


# ----------------------------------------------------------------------------- nodes (the four agents)
@_safe("forecast_agent")
def forecast_node(state):
    df = state.get("features")                            # the hourly job passes the freshly built table
    if df is None:
        df = fc_mod.load_feature_table(state["source"])
    out = fc_mod.forecast(df, degraded_note=state.get("degraded_note"))
    fc_mod.save_forecast(out)                              # appends to the Forecast Ledger
    fb = out[out["status"] == "fallback"]["metric"].unique().tolist()
    if state.get("degraded_note"):
        log_decision(state, "forecast_agent", "forecast_degraded", state["degraded_note"])
    age = pd.Timestamp(state["now"]) - df.index[-1]
    stale = f" STALE data: latest observation is {age} old." if age > STALE_AFTER else ""
    log_decision(state, "forecast_agent", "forecast_issued",
                 f"{out['metric'].nunique()} metrics x 24h, naive fallback for {fb or 'none'}.{stale}")
    return {"features": df, "forecast": out}


@_safe("alert_agent")
def alert_node(state):
    if state.get("forecast") is None:
        log_decision(state, "alert_agent", "skipped", "no forecast available in this run")
        return {"alerts": []}
    alerts = run_alert_agent(state["forecast"])
    src = pd.Series([a["text_source"] for a in alerts]).value_counts().to_dict() if alerts else {}
    log_decision(state, "alert_agent", f"{len(alerts)}_alerts", f"{[a['headline'] for a in alerts]} text sources: {src}")
    return {"alerts": alerts}


def route_report(state):
    if state.get("forecast") is None:
        log_decision(state, "report_agent", "report_skipped", "no forecast available in this run")
        return "skip"
    reason = report_reason(state)
    if reason:
        log_decision(state, "report_agent", "report_due", reason)
        return "report"
    log_decision(state, "report_agent", "report_skipped", "no new alert and last report is less than 24h old")
    return "skip"


@_safe("report_agent")
def report_node(state):
    reason = report_reason(state)
    report = run_report_agent(state["forecast"], state.get("alerts", []))
    log_decision(state, "report_agent", f"report_written_{report['source']}", f"reason={reason} headline={report['headline']}")
    ls = dict(state.get("ledger_state", {}))
    ls["last_report_at"] = state["now"]
    return {"report": report, "ledger_state": ls}


@_safe("drift_agent")
def drift_node(state):
    led = pd.read_csv(fc_mod.LEDGER) if fc_mod.LEDGER.exists() else None
    res = run_drift_agent(state["features"], led, fc_mod.load_registry(), now=pd.Timestamp(state["now"]).to_pydatetime())
    ev = [f"{e['drift_type']}:{e['metric']}={e['score']:.2f}" for e in res["events"]]
    log_decision(state, "drift_agent", f"drift_{res['action']}", f"events={ev or 'none'}")
    return {"drift": res}


def build_graph():
    g = StateGraph(State)
    g.add_node("forecast", forecast_node)
    g.add_node("alert", alert_node)
    g.add_node("report", report_node)
    g.add_node("drift", drift_node)
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", route_report, {"report": "report", "skip": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", END)
    return g.compile()


def run_graph(source="local", force_report=False, features_df=None, degraded_note=None):
    now = datetime.now(timezone.utc)
    state = {"source": source, "run_id": now.strftime("%Y%m%d_%H%M%S"), "now": now.isoformat(timespec="seconds"),
             "force_report": force_report, "ledger_state": load_ledger_state(), "errors": [], "alerts": []}
    if features_df is not None:
        state["features"] = features_df
    if degraded_note:
        state["degraded_note"] = degraded_note
    final = build_graph().invoke(state)
    ls = dict(final.get("ledger_state", {}))
    alert_ok = not any(e.startswith(("alert_agent", "forecast_agent")) for e in final.get("errors", [])) and final.get("forecast") is not None
    if alert_ok:                                                 # remember today's alerts only if alert/forecast agents worked
        ls["alert_signature"] = alert_signature(final["alerts"])
    ls["last_run_at"] = state["now"]
    save_ledger_state(ls)
    final["retrain_requested"] = final.get("drift", {}).get("action") == "retrain_requested"
    return final


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["local", "hopsworks"], default="local")
    ap.add_argument("--force-report", action="store_true")
    a = ap.parse_args()
    out = run_graph(a.source, a.force_report)
    print(f"\nerrors: {out.get('errors') or 'none'} | retrain requested: {out['retrain_requested']}")