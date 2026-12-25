"""SHAP explanations for the Ridge (delta) models -> /explain  (PNG per metric + CSV with top features).
The delta models predict the CHANGE over the next 24h, so SHAP shows what drives that change.
Usage: python explain.py
"""
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from features import METRICS, ROOT
from train import load_data, REG_TARGETS, MODELS_DIR, VAL_FRACTION

warnings.filterwarnings("ignore")
OUT = ROOT / "explain"
MODEL_KEY = "ridge_delta"


def latest_run():
    runs = sorted((MODELS_DIR / "runs").glob("*/classical_models.pkl"))
    if not runs:
        raise SystemExit("No trained models found. Run train.py first.")
    return runs[-1]


def main(source="local", top_k=12):
    OUT.mkdir(exist_ok=True)
    bundle = joblib.load(latest_run())
    feats, models = bundle["features"], bundle["models"][MODEL_KEY]
    df = load_data(source)
    cut = int(len(df) * (1 - VAL_FRACTION))
    X_train, X_val = df[feats].iloc[:cut - 24], df[feats].iloc[cut:]
    rows = []
    for t in REG_TARGETS:
        pipe = models[t]
        scaler, ridge = pipe[0], pipe[-1]
        Xs_bg, Xs_val = scaler.transform(X_train), scaler.transform(X_val)
        sv = shap.LinearExplainer(ridge, shap.maskers.Independent(Xs_bg, max_samples=1000)).shap_values(Xs_val)
        imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
        for rank, (f, v) in enumerate(imp.head(top_k).items(), 1):
            rows.append({"metric": t, "rank": rank, "feature": f, "mean_abs_shap": float(v)})

        fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
        top = imp.head(top_k)[::-1]
        ax[0].barh(top.index, top.values)
        ax[0].set_title(f"{t}: top features (mean |SHAP|)")
        plt.sca(ax[1])
        shap.summary_plot(sv, X_val, feature_names=feats, max_display=top_k, show=False, plot_size=None)
        ax[1].set_title(f"{t}: effect of feature values")
        fig.tight_layout()
        fig.savefig(OUT / f"shap_{t}.png", dpi=110)
        plt.close("all")
        print(f"{t:14s} top: {', '.join(imp.index[:3])}")
    pd.DataFrame(rows).to_csv(OUT / "shap_importance.csv", index=False)
    print(f"\nSaved plots and shap_importance.csv in {OUT}")


if __name__ == "__main__":
    main()