"""Alert Agent: fixed rules check all six metrics for hazards in the next 24h,
then an LLM writes alerts for the general public, sensitive groups and outdoor workers.
If the LLM fails (or returns bad JSON) every alert still gets a rule-based template text.

Run:  python -m agents.alert_agent     (from the src folder)
"""
import json
from datetime import datetime, timezone
import pandas as pd
from agents.llm import call_llm, parse_json
from features import ROOT

LATEST_FORECAST = ROOT / "data" / "processed" / "latest_forecast.csv"
ALERTS_JSON = ROOT / "data" / "processed" / "latest_alerts.json"
ALERT_LOG = ROOT / "logs" / "alerts.csv"
LEVELS = {1: "advisory", 2: "warning", 3: "severe"}

# metric -> (direction, [(threshold, level, label), ...])  checked from most severe to least
RULES = {
    "aqi": ("high", [(300, 3, "Hazardous air quality"), (200, 3, "Very unhealthy air quality"),
                     (150, 2, "Unhealthy air quality"), (100, 1, "Unhealthy air for sensitive groups")]),
    "temperature_high": ("high", [(40, 3, "Extreme heat"), (35, 2, "Heat warning"), (32, 1, "Hot weather")]),
    "temperature_low": ("low", [(-2, 3, "Hard freeze"), (0, 2, "Freezing temperatures"), (5, 1, "Cold weather")]),
    "precipitation": ("high", [(15, 3, "Extreme rainfall"), (7.6, 2, "Heavy rain"), (2.5, 1, "Moderate rain")]),
    "rain_prob": ("high", [(80, 1, "Rain very likely")]),
    "humidity_high": ("high", [(90, 1, "Very high humidity")]),
    "humidity_low": ("low", [(20, 1, "Very dry air")]),
    "uv_index": ("high", [(11, 3, "Extreme UV"), (8, 2, "Very high UV"), (6, 1, "High UV")]),
    "wind_speed": ("high", [(24.5, 3, "Storm-force wind"), (17.2, 2, "Gale-force wind"), (10.8, 1, "Strong wind")]),
}
SOURCE_COL = {"temperature_high": "temperature", "temperature_low": "temperature",
              "humidity_high": "humidity", "humidity_low": "humidity"}
UNITS = {"aqi": "AQI", "temperature": "°C", "precipitation": "mm/h", "rain_prob": "%",
         "humidity": "%", "uv_index": "UV", "wind_speed": "m/s"}

# Rule-based fallback text, used when the LLM fails
ADVICE = {
    "aqi": ("Air quality is poor; limit long outdoor activity and keep windows closed.",
            "Children, older adults and people with asthma or heart disease should stay indoors and use masks if they must go out.",
            "Wear an N95/FFP2 mask outdoors and take more indoor breaks."),
    "temperature_high": ("Hot weather expected; drink plenty of water and avoid midday sun.",
                         "Older adults and young children should stay cool and watch for heat exhaustion.",
                         "Work in the shade, rest often and drink water regularly."),
    "temperature_low": ("Cold weather expected; dress in warm layers.",
                        "Older adults, infants and people with heart or breathing conditions should stay warm indoors.",
                        "Wear insulated clothing and gloves and limit long exposure."),
    "precipitation": ("Rain expected; carry an umbrella and expect slippery roads and delays.",
                      "Take care on wet surfaces; people with mobility problems should avoid unnecessary travel.",
                      "Protect equipment, avoid low-lying areas and work carefully on wet surfaces."),
    "rain_prob": ("Rain is very likely; plan for wet conditions.",
                  "Take care on wet surfaces.", "Plan outdoor tasks around the rain."),
    "humidity_high": ("Very humid; it may feel warmer than the temperature shows.",
                      "People with breathing problems may find it harder to be outdoors.",
                      "Take extra water breaks."),
    "humidity_low": ("Very dry air; drink water and use moisturiser.",
                     "People with asthma or dry skin and eyes may feel discomfort.",
                     "Stay hydrated and protect your eyes and skin."),
    "uv_index": ("UV is high; use sunscreen and sunglasses and seek shade near midday.",
                 "Children, light-skinned people and anyone on photosensitive medication should avoid direct sun.",
                 "Wear a hat, long sleeves and SPF 30+ sunscreen; take breaks in the shade."),
    "wind_speed": ("Strong wind expected; secure loose objects outdoors.",
                   "Be careful when walking outside; dust may irritate those with breathing problems.",
                   "Avoid working at height and secure tools and materials."),
}


def check_rules(fc: pd.DataFrame):
    """fc: long forecast table (metric, target_time, forecast). Returns one hazard per triggered rule (worst hour)."""
    hazards = []
    for rule, (direction, steps) in RULES.items():
        col = SOURCE_COL.get(rule, rule)
        s = fc[fc["metric"] == col].set_index("target_time")["forecast"]
        if s.empty:
            continue
        t_peak = s.idxmax() if direction == "high" else s.idxmin()
        v = float(s[t_peak])
        for thr, level, label in steps:
            if (direction == "high" and v >= thr) or (direction == "low" and v <= thr):
                hazards.append({"rule": rule, "metric": col, "level": level, "level_name": LEVELS[level], "label": label,
                                "peak_value": round(v, 2), "unit": UNITS[col], "peak_time": str(t_peak), "threshold": thr})
                break
    return hazards


def fallback_text(h):
    g, s, w = ADVICE[h["rule"]]
    return {"headline": f"{h['label']} expected", "general_public": g, "sensitive_groups": s, "outdoor_workers": w}


SYSTEM = ("You write short public weather and air-quality alerts for Islamabad, Pakistan. "
          "Be calm, clear and practical. Use only the facts given. Reply with valid JSON only.")


def write_alerts_with_llm(hazards, wind_dir=None):
    """One LLM call for all hazards. Returns {rule: texts} for hazards the LLM answered correctly."""
    if not hazards:
        return {}
    items = [{"id": h["rule"], "hazard": h["label"], "level": h["level_name"], "forecast_peak": f"{h['peak_value']} {h['unit']}",
              "at_time_utc": h["peak_time"]} for h in hazards]
    ctx = f" Wind blows from about {wind_dir:.0f} degrees." if wind_dir is not None else ""
    prompt = ("Hazards forecast for the next 24 hours:\n" + json.dumps(items, ensure_ascii=False) + ctx +
              "\n\nFor EACH hazard write: headline (max 8 words), general_public (1-2 sentences), "
              "sensitive_groups (children, elderly, people with asthma/heart conditions; 1-2 sentences), "
              "outdoor_workers (1-2 sentences). Return JSON: "
              '{"alerts": [{"id": "...", "headline": "...", "general_public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}]}')
    text, ok = call_llm("alert_agent", SYSTEM, prompt, json_mode=True)
    data = parse_json(text) if ok else None
    out = {}
    if data and isinstance(data.get("alerts"), list):
        for a in data["alerts"]:
            if isinstance(a, dict) and all(isinstance(a.get(k), str) and a.get(k) for k in
                                           ("id", "headline", "general_public", "sensitive_groups", "outdoor_workers")):
                out[a["id"]] = a
    return out


def run_alert_agent(fc: pd.DataFrame):
    fc = fc.copy()
    fc["target_time"] = pd.to_datetime(fc["target_time"], utc=True)
    hazards = check_rules(fc)
    wd = fc[fc["metric"] == "wind_direction"]["forecast"]
    llm_texts = write_alerts_with_llm(hazards, float(wd.iloc[0]) if len(wd) else None)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    alerts = []
    for h in hazards:
        t = llm_texts.get(h["rule"])
        source = "llm" if t else "fallback"
        t = t or fallback_text(h)
        alerts.append({"created_at": now, **h, "headline": t["headline"], "general_public": t["general_public"],
                       "sensitive_groups": t["sensitive_groups"], "outdoor_workers": t["outdoor_workers"], "text_source": source})
    ALERTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(alerts, open(ALERTS_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if alerts:
        ALERT_LOG.parent.mkdir(exist_ok=True)
        pd.DataFrame(alerts).to_csv(ALERT_LOG, mode="a", header=not ALERT_LOG.exists(), index=False)
    return alerts


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    forecast = pd.read_csv(LATEST_FORECAST)
    result = run_alert_agent(forecast)
    print(f"{len(result)} alert(s)")
    for a in result:
        print(f"\n[{a['level_name'].upper()}] {a['headline']}  (peak {a['peak_value']} {a['unit']} at {a['peak_time']}, text: {a['text_source']})")
        print("  public   :", a["general_public"])
        print("  sensitive:", a["sensitive_groups"])
        print("  workers  :", a["outdoor_workers"])
