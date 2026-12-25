"""Hopsworks Model Registry: push the best model of each metric, pull the best models for forecasting.

One registry model per metric ('forecast_aqi', 'forecast_temperature', ...), each version holds ONLY the files
that metric's model needs (a few KB to MB). Replace rule: a new version is pushed only if its validation RMSE is
lower than the RMSE of the current best version in the registry; otherwise the current model is kept.

  python hops_registry.py push [--run RUN_ID]   # after train.py (default: latest run)
  python hops_registry.py pull                  # before forecasting: rebuilds models/registry.json + models/runs/hops_<metric>/
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
import joblib
from features import METRICS, ROOT
from train import MODELS_DIR


def model_name(metric):
    return f"forecast_{metric}"


def reg_targets_for(metric):
    return ["wind_dir_sin", "wind_dir_cos"] if metric == "wind_direction" else [metric]


def build_bundle(metric, entry, out_dir: Path):
    """Copy only what this metric's model needs, in the same layout forecast.py reads."""
    run_dir, key, targets = MODELS_DIR / "runs" / entry["run"], entry["model"], reg_targets_for(metric)
    out_dir.mkdir(parents=True, exist_ok=True)
    if key == "sarimax":
        meta = json.load(open(run_dir / "sarimax_params.json"))
        meta["params"] = {t: meta["params"][t] for t in targets}
        json.dump(meta, open(out_dir / "sarimax_params.json", "w"))
    elif key == "lstm":
        for f in ("lstm.keras", "lstm_scalers.pkl"):
            shutil.copy(run_dir / f, out_dir / f)
    else:
        b = joblib.load(run_dir / "classical_models.pkl")
        joblib.dump({"features": b["features"], "models": {key: {t: b["models"][key][t] for t in targets}}},
                    out_dir / "classical_models.pkl")
    json.dump({"metric": metric, **entry}, open(out_dir / "meta.json", "w"))


def _current_best_rmse(mr, metric):
    try:
        best = mr.get_best_model(model_name(metric), "rmse", "min")
    except Exception:
        return None, None
    m = getattr(best, "training_metrics", None) or {}
    return best, m.get("rmse")


def push(mr, run=None):
    reg = json.load(open(MODELS_DIR / "registry.json"))
    run = run or sorted(p.name for p in (MODELS_DIR / "runs").iterdir())[-1]
    for m in METRICS:
        entry = reg.get(m)
        if not entry or entry["run"] != run:
            print(f"  {m:15s} skipped (this run did not produce a new best model)")
            continue
        try:
            _, cur = _current_best_rmse(mr, m)
            if cur is not None and not entry["rmse"] < cur:
                print(f"  {m:15s} KEPT current registry model (rmse {cur}); new {entry['model']} {entry['rmse']} not better")
                continue
            tmp = Path(tempfile.mkdtemp()) / m
            build_bundle(m, entry, tmp)
            model = mr.python.create_model(
                name=model_name(m), metrics={"rmse": entry["rmse"], "naive_rmse": entry["naive_rmse"]},
                description=f"{entry['model']} for {m} (run {entry['run']})")
            model.save(str(tmp))
            print(f"  {m:15s} PUSHED {entry['model']} (rmse {entry['rmse']}; previous {cur})")
        except Exception as e:                      # one failing metric must not block the others
            print(f"  {m:15s} FAILED to push: {type(e).__name__}: {str(e)[:120]}")


def pull(mr):
    reg = {}
    for m in METRICS:
        try:
            best = mr.get_best_model(model_name(m), "rmse", "min")
            path = Path(best.download())
            meta_file = next(path.rglob("meta.json"))
            dst = MODELS_DIR / "runs" / f"hops_{m}"
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(meta_file.parent, dst)
            meta = json.load(open(meta_file))
            reg[m] = {"model": meta["model"], "rmse": meta["rmse"], "naive_rmse": meta.get("naive_rmse"),
                      "run": f"hops_{m}", "version": getattr(best, "version", None)}
            print(f"  {m:15s} {meta['model']} (rmse {meta['rmse']}, version {reg[m]['version']})")
        except Exception as e:
            print(f"  {m:15s} could not pull: {type(e).__name__}: {str(e)[:100]} -> forecast will use the naive fallback")
    (MODELS_DIR).mkdir(exist_ok=True)
    json.dump(reg, open(MODELS_DIR / "registry.json", "w"), indent=2)
    return reg


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--run")
    a = ap.parse_args()
    from hopsworks_utils import connect
    project, _ = connect()
    mr = project.get_model_registry()
    push(mr, a.run) if a.action == "push" else pull(mr)