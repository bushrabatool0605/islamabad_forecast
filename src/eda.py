"""EDA for every target metric. Saves plots + summary table to /eda (used later by the dashboard)."""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from features import METRICS, RAW_CSV, ROOT

warnings.filterwarnings("ignore")
OUT = ROOT / "eda"
TRAIN_CSV = ROOT / "data" / "processed" / "training.csv"
UNITS = {"aqi": "AQI", "temperature": "°C", "precipitation": "mm", "rain_prob": "%",
         "humidity": "%", "uv_index": "UV", "wind_speed": "m/s", "wind_direction": "°"}


def plot_metric(df, m):
    s = df[m]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"EDA: {m} ({UNITS[m]})", fontsize=14)

    ax[0, 0].plot(s.index, s, lw=0.5, alpha=0.6, label="hourly")
    ax[0, 0].plot(s.index, s.rolling(24).mean(), lw=1.5, label="24h mean")
    ax[0, 0].set_title("Time series"); ax[0, 0].legend()

    sns.histplot(s, kde=True, ax=ax[0, 1])
    ax[0, 1].set_title("Distribution")

    g = s.groupby(s.index.hour)
    ax[1, 0].plot(g.mean().index, g.mean().values)
    ax[1, 0].fill_between(g.mean().index, (g.mean() - g.std()).values, (g.mean() + g.std()).values, alpha=0.2)
    ax[1, 0].set_title("Daily pattern (mean ± std by hour, UTC)"); ax[1, 0].set_xlabel("hour")

    plot_acf(s.dropna(), lags=72, ax=ax[1, 1])
    ax[1, 1].set_title("Autocorrelation (72h)")

    fig.tight_layout()
    fig.savefig(OUT / f"{m}.png", dpi=110)
    plt.close(fig)


def summarize(df, m):
    s = df[m].dropna()
    naive = s.shift(24)
    ok = naive.notna()
    adf_p = adfuller(s)[1] if s.nunique() > 1 else np.nan
    return {
        "metric": m, "mean": s.mean(), "std": s.std(), "min": s.min(), "max": s.max(),
        "skew": s.skew(), "zero_share_%": (s == 0).mean() * 100,
        "lag24_autocorr": s.autocorr(24), "ADF_p": adf_p,
        "stationary(p<0.05)": bool(adf_p < 0.05),
        "naive24_RMSE": float(np.sqrt(((s[ok] - naive[ok]) ** 2).mean())),
    }


def run():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(TRAIN_CSV, index_col=0, parse_dates=True)

    rows = []
    for m in METRICS:
        plot_metric(df, m)
        rows.append(summarize(df, m))
    summary = pd.DataFrame(rows).round(3)
    summary.to_csv(OUT / "summary.csv", index=False)

    cols = METRICS + ["pm25", "pm10", "aqi_aqicn", "aqi_ow"]
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation between metrics")
    plt.tight_layout(); plt.savefig(OUT / "correlation.png", dpi=110); plt.close()

    # which hours of the day / months have most missing raw values (data-quality view)
    raw = pd.read_csv(RAW_CSV, parse_dates=["timestamp"])
    miss = raw.isna().mean().mul(100).round(2)
    miss.to_csv(OUT / "missing_pct.csv", header=["missing_%"])

    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print("\nMissing % in raw data:\n", miss[miss > 0] if (miss > 0).any() else "none")
    print(f"\nSaved plots + tables in: {OUT}")


if __name__ == "__main__":
    run()