"""Diagnostic: shows WHY data drift fired (reference vs live statistics). Run from src:  python check_drift_ref.py"""
import pandas as pd
import agents.drift_agent as D
from forecast import load_feature_table

df = load_feature_table("local")
ref, kind = D.reference_window(df)
cur = df.iloc[-D.CURRENT_HOURS:]
print(f"reference: {kind} | {len(ref)} rows | {ref.index.min():%Y-%m-%d} -> {ref.index.max():%Y-%m-%d}")
print(f"live     : {len(cur)} rows | {cur.index.min():%Y-%m-%d} -> {cur.index.max():%Y-%m-%d}\n")
pd.set_option("display.width", 160)
for m in ["aqi", "temperature"]:
    t = pd.DataFrame({"reference": ref[m].describe(), "live": cur[m].describe()}).loc[["mean", "std", "min", "50%", "max"]]
    print(m); print(t.round(1).to_string()); print()