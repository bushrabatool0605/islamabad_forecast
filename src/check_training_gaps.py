"""Measures what the hourly-index gaps in the training table really affect (nothing is changed).
   python check_training_gaps.py --source hopsworks      (or --source local)
"""
import argparse
import numpy as np
import pandas as pd
import train as T

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["local", "hopsworks"], default="local")
df = T.load_data(ap.parse_args().source)
idx, n = df.index, len(df)
one = pd.Timedelta(hours=1)
step = idx.to_series().diff()
holes = step[step > one]
cut = int(n * (1 - T.VAL_FRACTION)); train_end = cut - T.PURGE_HOURS
origins = np.arange(cut, n, T.EVAL_STEP)

print(f"rows: {n} | {idx[0]:%Y-%m-%d %H:%M} -> {idx[-1]:%Y-%m-%d %H:%M} | expected hourly rows: {int((idx[-1]-idx[0])/one)+1} | missing hours: {int((step[step > one]/one - 1).sum())}")
print(f"holes: {len(holes)}")
for t, d in holes.head(15).items():
    p = idx.get_loc(t)
    where = "TRAIN" if p < train_end else ("PURGE" if p < cut else "VALIDATION")
    print(f"  before {t:%Y-%m-%d %H:%M}: {int(d/one)-1} hours missing  [{where}, row {p} of {n}]")

lo = idx[train_end - 1] + pd.Timedelta(hours=T.HORIZON_HOURS if hasattr(T, "HORIZON_HOURS") else 24)
print(f"\n1) split: last training row {idx[train_end-1]:%Y-%m-%d %H:%M} (its target is at {lo:%Y-%m-%d %H:%M}); first validation row {idx[cut]:%Y-%m-%d %H:%M}")
print(f"   leakage between training targets and validation period: {'NO' if lo <= idx[cut] else 'YES'} (gap between them: {(idx[cut]-idx[train_end-1])/one:.0f} h)")
print(f"2) Ridge / Random Forest: rows are independent (features are computed at ingestion) -> only the missing hours themselves are lost")

span = idx.to_series().diff(periods=T.LSTM_WINDOW - 1)
bad_pos = np.where(span.values[T.LSTM_WINDOW - 1:] != np.timedelta64(23, "h"))[0] + T.LSTM_WINDOW - 1
in_train = int((bad_pos < train_end).sum())
bad_orig = int(np.isin(origins, bad_pos).sum())
print(f"3) LSTM windows (24 consecutive rows) that cross a hole: {len(bad_pos)} (training samples {in_train}, of {train_end}; evaluation origins {bad_orig} of {len(origins)})")

first_fit = max(0, train_end - T.SARIMAX_FIT_HOURS)
holes_pos = np.array([idx.get_loc(t) for t in holes.index]) if len(holes) else np.array([], dtype=int)
in_fit = int(((holes_pos > first_fit) & (holes_pos < train_end)).sum())
after = holes_pos[holes_pos >= train_end]
affected = int((origins >= after.min()).sum()) if len(after) else 0
print(f"4) SARIMAX (treats rows as consecutive hours): holes inside its fit window (last {T.SARIMAX_FIT_HOURS} rows before the split): {in_fit}; "
      f"evaluation origins after the first validation-period hole (state no longer aligned): {affected} of {len(origins)}")
print("\nReading: the models that use precomputed features (Ridge / RF) are unaffected by holes; SARIMAX and LSTM are the only ones that rely on consecutive rows.")