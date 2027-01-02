"""Hourly job run by GitHub Actions:
   restore state -> ingest new data -> pull best models -> run the agent graph -> store logs in the Feature Store.
   python run_hourly.py                  (Hopsworks, normal mode)
   python run_hourly.py --store local    (CSV files, for testing)
"""
import argparse
import os
import sys
import traceback
from datetime import datetime, timezone
import pandas as pd
from dotenv import load_dotenv
import forecast as fc_mod
from ingest import run_ingest, LocalStore, HopsStore
from hops_logs import HopsLogStore, pull_state, push_new
from agents.graph import run_graph, log_decision


def merge_features(hist: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([hist.reindex(columns=new.columns), new])
    return df[~df.index.duplicated(keep="last")].sort_index()


def set_github_output(**kv):
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            for k, v in kv.items():
                f.write(f"{k}={str(v).lower()}\n")


def main(store_kind="hopsworks", pull_models=True, logstore=None, now=None):
    load_dotenv()
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    mr = None
    if store_kind == "hopsworks":
        from hopsworks_utils import connect
        project, fs = connect()
        store, logstore = HopsStore(project, fs), HopsLogStore(fs)
        mr = project.get_model_registry() if pull_models else None
    else:
        store = LocalStore()

    baseline = {}
    if logstore is not None:
        try:
            baseline = pull_state(logstore, now)
            print(f"restored state: {baseline}")
        except Exception as e:
            print(f"WARNING could not restore state from the Feature Store ({type(e).__name__}: {str(e)[:3000]})")
            traceback.print_exc()

    res = run_ingest(store, now)                                   # an ingest failure stops the job (non-zero exit)
    log_decision({"run_id": now.strftime("%Y%m%d_%H%M%S")}, "ingestion",
                 "ingest_ok" if not res["failed_sources"] else "ingest_partial",
                 f"failed sources: {res['failed_sources'] or 'none'}; catch-up: {res['catchup_filled']} of {res['catchup_missing']} missing hours filled")

    hist = store.read_features() if store_kind == "hopsworks" else fc_mod.load_feature_table("local")
    features = merge_features(hist, res["features_forecast"])      # continuous table (imputed gaps kept in memory only)
    degraded = (f"{res['imputed_recent_hours']} imputed outage hours among the last 47 hours of input data"
                if res["imputed_recent_hours"] else None)

    if mr is not None:
        try:
            from hops_registry import pull
            pull(mr)
        except Exception as e:
            print(f"WARNING model pull failed ({type(e).__name__}: {str(e)[:3000]}); forecast uses what is on disk / naive fallback")

    final = run_graph(source="local", features_df=features, degraded_note=degraded)

    if logstore is not None:
        try:
            push_new(logstore, baseline)
        except Exception as e:
            print(f"WARNING could not store logs ({type(e).__name__}: {str(e)[:3000]})")
            traceback.print_exc()

    set_github_output(retrain=final.get("retrain_requested", False))
    print(f"done | agent errors: {final.get('errors') or 'none'} | retrain requested: {final.get('retrain_requested')}")
    return final


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", choices=["local", "hopsworks"], default="hopsworks")
    ap.add_argument("--no-model-pull", action="store_true")
    a = ap.parse_args()
    try:
        main(a.store, pull_models=not a.no_model_pull)
    except Exception:
        traceback.print_exc()
        sys.exit(1)