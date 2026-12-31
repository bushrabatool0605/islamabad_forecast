"""Diagnostic: why did data drift fire? Shows reference vs live statistics and weekly means.
   python check_drift_ref.py                    (metrics that crossed the PSI threshold, local data)
   python check_drift_ref.py wind_speed --source hopsworks
"""
import argparse
import pandas as pd
import agents.drift_agent as D
from forecast import load_feature_table

ap = argparse.ArgumentParser()
ap.add_argument("metrics", nargs="*")
ap.add_argument("--source", choices=["local", "hopsworks"], default="local")
a = ap.parse_args()
df = load_feature_table(a.source)
ref, kind = D.reference_window(df)
cur = df.iloc[-D.CURRENT_HOURS:]
print(f"reference: {kind} | {len(ref)} rows | {ref.index.min():%Y-%m-%d} -> {ref.index.max():%Y-%m-%d}")
print(f"live     : {len(cur)} rows | {cur.index.min():%Y-%m-%d} -> {cur.index.max():%Y-%m-%d}\n")
pd.set_option("display.width", 160)
scores = {m: (D.psi(ref[m], cur[m]), D.shift_in_std(ref, cur, m)) for m in D.METRICS}
print("PSI / shift in reference std per metric (data drift needs PSI > 0.25 AND shift > 1.0):")
print(pd.DataFrame(scores, index=["psi", "shift_std"]).T.round(3).to_string(), "\n")
metrics = a.metrics or [m for m, (p, _) in scores.items() if p > D.PSI_THRESHOLD] or ["aqi", "temperature"]
for m in metrics:
    t = pd.DataFrame({"reference": ref[m].describe(), "live": cur[m].describe()}).loc[["mean", "std", "min", "50%", "max"]]
    print(m); print(t.round(2).to_string(), "\n")
    weekly = df[m].resample("W").mean().tail(10).round(2)
    print(f"weekly mean of {m} (last 10 weeks):"); print(weekly.to_string(), "\n")