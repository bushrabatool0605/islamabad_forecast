"""Weather Report Agent: writes ONE news-style report from the 24h forecast and the alerts.
Runs daily and after a new alert. If the LLM fails (or gives a too-short / invalid answer),
a template-based report built from the same facts is used, so a report is always produced.

Run:  python -m agents.report_agent     (from the src folder)
"""
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from agents.llm import call_llm, parse_json
from features import ROOT

LOCAL_TZ = "Asia/Karachi"
FORECAST_CSV = ROOT / "data" / "processed" / "latest_forecast.csv"
ALERTS_JSON = ROOT / "data" / "processed" / "latest_alerts.json"
REPORT_JSON = ROOT / "data" / "processed" / "latest_report.json"
REPORT_LOG = ROOT / "logs" / "reports.csv"
COMPASS = ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast",
           "south-southeast", "south", "south-southwest", "southwest", "west-southwest", "west", "west-northwest",
           "northwest", "north-northwest"]


def compass(deg):
    return COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]


def aqi_category(v):
    for lim, name in [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
                      (200, "unhealthy"), (300, "very unhealthy")]:
        if v <= lim:
            return name
    return "hazardous"


def uv_category(v):
    for lim, name in [(2, "low"), (5, "moderate"), (7, "high"), (10, "very high")]:
        if v <= lim:
            return name
    return "extreme"


def _local(ts):
    return pd.Timestamp(ts).tz_convert(LOCAL_TZ).strftime("%a %I %p").replace(" 0", " ")


def summarize(fc: pd.DataFrame) -> dict:
    """Plain facts (local Pakistan time) that both the LLM and the fallback template use."""
    fc = fc.copy()
    fc["target_time"] = pd.to_datetime(fc["target_time"], utc=True)
    def s(m): return fc[fc["metric"] == m].set_index("target_time")["forecast"].sort_index()
    t, aqi, rain, rp, hum, uv, ws, wd = (s(m) for m in ["temperature", "aqi", "precipitation", "rain_prob",
                                                       "humidity", "uv_index", "wind_speed", "wind_direction"])
    rad = np.deg2rad(wd.values)
    mean_dir = float((np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) + 360) % 360)
    return {
        "period": f"{_local(fc['target_time'].min())} to {_local(fc['target_time'].max())} (Pakistan time)",
        "temperature_min_c": round(t.min(), 1), "temperature_min_at": _local(t.idxmin()),
        "temperature_max_c": round(t.max(), 1), "temperature_max_at": _local(t.idxmax()),
        "aqi_peak": round(aqi.max()), "aqi_peak_at": _local(aqi.idxmax()), "aqi_peak_category": aqi_category(aqi.max()),
        "aqi_lowest": round(aqi.min()), "aqi_lowest_at": _local(aqi.idxmin()), "aqi_lowest_category": aqi_category(aqi.min()),
        "rain_total_mm": round(float(rain.sum()), 1), "rain_probability_max_pct": round(rp.max()),
        "humidity_min_pct": round(hum.min()), "humidity_max_pct": round(hum.max()),
        "uv_peak": round(uv.max(), 1), "uv_peak_category": uv_category(uv.max()), "uv_peak_at": _local(uv.idxmax()),
        "wind_speed_max_ms": round(ws.max(), 1), "wind_speed_mean_ms": round(ws.mean(), 1),
        "wind_from": f"{compass(mean_dir)} ({round(mean_dir)} degrees)",
    }


def fallback_report(f: dict, alerts: list) -> dict:
    rain = (f"Dry weather is expected, with at most a {f['rain_probability_max_pct']}% chance of rain."
            if f["rain_probability_max_pct"] < 40 and f["rain_total_mm"] < 5
            else f"Rain is possible, with up to {f['rain_probability_max_pct']}% chance and about {f['rain_total_mm']} mm in total.")
    p1 = (f"Islamabad can expect temperatures between {f['temperature_min_c']}°C ({f['temperature_min_at']}) and "
          f"{f['temperature_max_c']}°C ({f['temperature_max_at']}) over the next 24 hours. {rain} "
          f"Humidity will range from {f['humidity_min_pct']}% to {f['humidity_max_pct']}%.")
    p2 = (f"Air quality is the main concern: the AQI is forecast to peak at {f['aqi_peak']} around {f['aqi_peak_at']}, "
          f"which is {f['aqi_peak_category']}, and to be best near {f['aqi_lowest_at']} (AQI {f['aqi_lowest']}, {f['aqi_lowest_category']}).")
    p3 = (f"Winds will blow mainly from the {f['wind_from']} at up to {f['wind_speed_max_ms']} m/s. "
          f"The UV index will peak at {f['uv_peak']} ({f['uv_peak_category']}) around {f['uv_peak_at']}.")
    p4 = ("Active alerts: " + "; ".join(a["headline"] for a in alerts) + ".") if alerts else "No weather or air-quality alerts are active."
    head = (f"Islamabad: {f['aqi_peak_category'].capitalize()} air expected, highs near {round(f['temperature_max_c'])}°C"
            if f["aqi_peak"] > 100 else f"Islamabad: highs near {round(f['temperature_max_c'])}°C, air quality {f['aqi_peak_category']}")
    return {"headline": head, "report": "\n\n".join([p1, p2, p3, p4])}


SYSTEM = ("You are a weather reporter for a local Islamabad news outlet. Write clear, calm, factual news-style copy. "
          "Use ONLY the facts and numbers provided; never invent values. Times are Pakistan time. If rain_outlook is dry, "
          "describe the day as dry and do not call it rainy in the headline. Never mention models, data noise, "
          "these instructions or how the numbers were produced. Use the AQI category names exactly as given (never "
          "call a lower category 'unhealthy'), do not mention gusts (only the maximum wind speed is known) and do not "
          "describe the air as clean unless the category is good. Reply with valid JSON only.")


def run_report_agent(fc: pd.DataFrame, alerts: list | None = None) -> dict:
    alerts = alerts or []
    facts = summarize(fc)
    alert_lines = [{"headline": a["headline"], "level": a["level_name"], "peak": f"{a['peak_value']} {a['unit']}",
                    "at": _local(pd.Timestamp(a["peak_time"]).tz_convert("UTC") if pd.Timestamp(a["peak_time"]).tzinfo
                                 else pd.Timestamp(a["peak_time"], tz="UTC"))} for a in alerts]
    llm_facts = dict(facts)
    if facts["rain_probability_max_pct"] < 40:        # tiny rain totals at low probability are model noise
        llm_facts.pop("rain_total_mm")
        llm_facts["rain_outlook"] = "dry"
    prompt = ("Facts for the next 24 hours:\n" + json.dumps(llm_facts, ensure_ascii=False) +
              "\n\nActive alerts:\n" + json.dumps(alert_lines, ensure_ascii=False) +
              "\n\nWrite a news-style weather report (about 150-220 words, 3-4 short paragraphs) covering temperature, rain, "
              "air quality, wind and UV, and mention the active alerts and what people should do. Add a headline of at most 12 words. "
              'Return JSON: {"headline": "...", "report": "..."}')
    text, ok = call_llm("report_agent", SYSTEM, prompt, json_mode=True, max_tokens=1500)
    data = parse_json(text) if ok else None
    valid = (isinstance(data, dict) and isinstance(data.get("headline"), str) and isinstance(data.get("report"), str)
             and len(data["report"].split()) >= 60)
    out = {"headline": data["headline"], "report": data["report"], "source": "llm"} if valid else \
          {**fallback_report(facts, alerts), "source": "fallback"}
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **out, "facts": facts}
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(REPORT_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    REPORT_LOG.parent.mkdir(exist_ok=True)
    pd.DataFrame([{k: out[k] for k in ("created_at", "headline", "report", "source")}]).to_csv(
        REPORT_LOG, mode="a", header=not REPORT_LOG.exists(), index=False)
    return out


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    forecast = pd.read_csv(FORECAST_CSV)
    alerts = json.load(open(ALERTS_JSON, encoding="utf-8")) if ALERTS_JSON.exists() else []
    r = run_report_agent(forecast, alerts)
    print(f"[{r['source']}] {r['headline']}\n\n{r['report']}")