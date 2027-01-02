"""Hopsworks Model Registry: push the best model of each metric, pull the best models for forecasting.

One registry model per metric ('forecast_aqi', 'forecast_temperature', ...), each version holds ONLY the files
that metric's model needs (a few KB to MB). Replace rule: a new version is pushed only if its validation RMSE is
lower than the RMSE of the current best version in the registry; otherwise the current model is kept.

  python hops_registry.py push [--run RUN_ID]   # after train.py (default: latest run)
  python hops_registry.py pull                  # before forecasting: rebuilds models/registry.json + models/runs/hops_<metric>/
  python hops_registry.py list [--check]        # every version of every model; --check also tries to load each one here

Compatibility rules (pickled models can only be loaded by the library version that wrote them):
  * pull  : versions are tried from best to worst; the first one that LOADS in this environment is used
            (so one model pickled by another scikit-learn version never forces a naive fallback)
  * push  : a new model is compared with the best version that loads here, not with a broken one
  * "better" = lower RMSE / naive RMSE, because absolute RMSE depends on the validation period (winter vs summer)
"""
import argparse
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
import joblib
import numpy
import sklearn
from features import METRICS, ROOT
from train import MODELS_DIR


def model_name(metric):
    return f"forecast_{metric}"


def reg_targets_for(metric):
    return ["wind_dir_sin", "wind_dir_cos"] if metric == "wind_direction" else [metric]


def env_versions():
    v = {"sklearn": sklearn.__version__, "numpy": numpy.__version__}
    try:
        import statsmodels
        v["statsmodels"] = statsmodels.__version__
    except Exception:
        pass
    return v


def skill(model):
    """RMSE divided by the naive-baseline RMSE measured on the SAME validation window (lower = better)."""
    m = getattr(model, "training_metrics", None) or {}
    r, n = m.get("rmse"), m.get("naive_rmse")
    return r / n if r is not None and n else float("inf")


def all_versions(mr, metric):
    try:
        models = list(mr.get_models(model_name(metric)))
    except Exception:
        try:
            models = [mr.get_best_model(model_name(metric), "rmse", "min")]
        except Exception:
            models = []
    return sorted(models, key=skill)


def unloadable_reason(bundle_dir: Path):
    """None if this environment can use the bundle, otherwise the exact reason."""
    try:
        if (bundle_dir / "classical_models.pkl").exists():
            joblib.load(bundle_dir / "classical_models.pkl")
        if (bundle_dir / "lstm.keras").exists() and importlib.util.find_spec("tensorflow") is None:
            return "needs TensorFlow (not installed here)"
        if (bundle_dir / "sarimax_params.json").exists():
            json.load(open(bundle_dir / "sarimax_params.json"))
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:140]}"
    return None


def fetch_bundle(model):
    path = Path(model.download())
    return next(path.rglob("meta.json")).parent


def best_loadable(mr, metric):
    """(model, bundle_dir, skipped) for the best version that loads in this environment."""
    skipped = []
    for m in all_versions(mr, metric):
        try:
            d = fetch_bundle(m)
        except Exception as e:
            skipped.append((getattr(m, "version", "?"), f"download failed: {type(e).__name__}"))
            continue
        why = unloadable_reason(d)
        if why is None:
            return m, d, skipped
        skipped.append((getattr(m, "version", "?"), why))
    return None, None, skipped


def build_bundle(metric, entry, out_dir: Path):
    """Copy only what this metric's model needs, in the same layout forecast.py reads."""
    run_dir, key, targets = MODELS_DIR / "runs" / entry["run"], entry["model"], reg_targets_for(metric)
    out_dir.mkdir(parents=True, exist_ok=True)
    if key == "naive_24h":
        pass                                            # nothing to store: the forecast is the value of 24 hours ago
    elif key == "sarimax":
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
    json.dump({"metric": metric, **entry, "env": env_versions()}, open(out_dir / "meta.json", "w"))


def push(mr, run=None):
    reg = json.load(open(MODELS_DIR / "registry.json"))
    run = run or sorted(p.name for p in (MODELS_DIR / "runs").iterdir())[-1]
    for m in METRICS:
        entry = reg.get(m)
        if not entry or entry["run"] != run:
            print(f"  {m:15s} skipped (this run did not produce a new best model)")
            continue
        try:
            new_skill = 1.0 if entry["model"] == "naive_24h" else (entry["rmse"] / entry["naive_rmse"] if entry.get("naive_rmse") else float("inf"))
            cur_model, _, skipped = best_loadable(mr, m)
            for v, why in skipped:
                print(f"  {m:15s} note: registry version {v} cannot be loaded here ({why}); ignored for the comparison")
            cur = skill(cur_model) if cur_model is not None else None
            if cur is not None and not new_skill < cur:
                print(f"  {m:15s} KEPT version {cur_model.version} (rmse/naive {cur:.3f}); new {entry['model']} {new_skill:.3f} not better")
                continue
            tmp = Path(tempfile.mkdtemp()) / m
            build_bundle(m, entry, tmp)
            env = env_versions()
            model = mr.python.create_model(
                name=model_name(m), metrics={"rmse": entry["rmse"], "naive_rmse": entry["naive_rmse"]},
                description=f"{entry['model']} for {m} (run {entry['run']}); sklearn {env['sklearn']}, numpy {env['numpy']}")
            model.save(str(tmp))
            print(f"  {m:15s} PUSHED {entry['model']} (rmse/naive {new_skill:.3f}; previous usable {'none' if cur is None else f'{cur:.3f}'})")
        except Exception as e:                      # one failing metric must not block the others
            print(f"  {m:15s} FAILED to push: {type(e).__name__}: {str(e)[:200]}")


def pull(mr):
    reg = {}
    for m in METRICS:
        try:
            best, d, skipped = best_loadable(mr, m)
            for v, why in skipped:
                print(f"  {m:15s} skipped version {v}: {why}")
            if best is None:
                print(f"  {m:15s} no usable version -> forecast will use the naive fallback")
                continue
            dst = MODELS_DIR / "runs" / f"hops_{m}"
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(d, dst)
            meta = json.load(open(dst / "meta.json"))
            reg[m] = {"model": meta["model"], "rmse": meta["rmse"], "naive_rmse": meta.get("naive_rmse"),
                      "run": f"hops_{m}", "version": getattr(best, "version", None)}
            print(f"  {m:15s} {meta['model']} (rmse {meta['rmse']}, version {reg[m]['version']})")
        except Exception as e:
            print(f"  {m:15s} could not pull: {type(e).__name__}: {str(e)[:200]} -> naive fallback")
    MODELS_DIR.mkdir(exist_ok=True)
    json.dump(reg, open(MODELS_DIR / "registry.json", "w"), indent=2)
    return reg


def list_models(mr, check=False):
    print(f"this environment: {env_versions()}")
    for m in METRICS:
        print(f"\n{m}")
        for mod in all_versions(mr, m):
            mt = getattr(mod, "training_metrics", None) or {}
            line = f"  v{getattr(mod, 'version', '?')}: rmse {mt.get('rmse')} | naive {mt.get('naive_rmse')} | rmse/naive {skill(mod):.3f} | {getattr(mod, 'description', '')}"
            if check:
                try:
                    why = unloadable_reason(fetch_bundle(mod))
                except Exception as e:
                    why = f"download failed: {type(e).__name__}"
                line += f" | loads here: {'YES' if why is None else 'NO - ' + why}"
            print(line)


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull", "list"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run")
    a = ap.parse_args()
    from hopsworks_utils import connect
    project, _ = connect()
    mr = project.get_model_registry()
    if a.action == "push":
        push(mr, a.run)
    elif a.action == "pull":
        pull(mr)
    else:
        list_models(mr, a.check)