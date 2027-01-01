"""Fetch raw weather + air-quality data for Islamabad from 3 sources.
Every source raises a clear error (without ever printing the API key) so failed sources can be logged and imputed."""
import time
import requests
import pandas as pd
from datetime import datetime, timezone
from config import LAT, LON, OPENWEATHER_KEY, AQICN_TOKEN


def _scrub(text: str) -> str:
    for secret in (OPENWEATHER_KEY, AQICN_TOKEN):
        if secret:
            text = text.replace(secret, "***")
    return text


def _get_json(name, url, params, retries=2):
    """GET with retries. Error messages are scrubbed because they end up in public logs and the Feature Store."""
    last = f"{name}: unknown error"
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, params=params, timeout=15)
            try:
                data = r.json()
            except ValueError:
                data = {"raw": r.text[:100]}
            if r.status_code == 200:
                return data
            last = f"{name} HTTP {r.status_code}: {str(data)[:120]}"
            if r.status_code in (400, 401, 403, 404):      # wrong key / bad request: retrying will not help
                break
        except Exception as e:
            last = f"{name} {type(e).__name__}: {str(e)[:100]}"
        time.sleep(2 ** attempt)
    raise RuntimeError(_scrub(last))


def fetch_openweather():
    w = _get_json("OpenWeather weather", "https://api.openweathermap.org/data/2.5/weather",
                  {"lat": LAT, "lon": LON, "appid": OPENWEATHER_KEY, "units": "metric"})
    p = _get_json("OpenWeather air_pollution", "https://api.openweathermap.org/data/2.5/air_pollution",
                  {"lat": LAT, "lon": LON, "appid": OPENWEATHER_KEY})
    try:
        return {
            "ow_temp": w["main"]["temp"],
            "ow_humidity": w["main"]["humidity"],
            "ow_wind_speed": w["wind"]["speed"],
            "ow_wind_deg": w["wind"].get("deg"),
            "ow_rain_1h": w.get("rain", {}).get("1h", 0.0),
            "ow_pm25": p["list"][0]["components"]["pm2_5"],
            "ow_pm10": p["list"][0]["components"]["pm10"],
        }
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"OpenWeather unexpected response (missing {e}): {str(w)[:80]} | {str(p)[:80]}")


def fetch_aqicn():
    r = _get_json("AQICN", f"https://api.waqi.info/feed/geo:{LAT};{LON}/", {"token": AQICN_TOKEN})
    if r.get("status") != "ok":
        raise RuntimeError(_scrub(f"AQICN status {r.get('status')}: {str(r.get('data'))[:100]}"))
    try:
        return {"aqicn_aqi": float(r["data"]["aqi"])}      # the station may report "-" when it is offline
    except (KeyError, TypeError, ValueError) as e:
        raise RuntimeError(f"AQICN no usable AQI value ({type(e).__name__}): {str(r.get('data'))[:80]}")


def fetch_openmeteo():
    """Free, no key. Gives UV index and rain probability (not in OpenWeather free plan)."""
    r = _get_json("Open-Meteo", "https://api.open-meteo.com/v1/forecast", {
        "latitude": LAT, "longitude": LON, "hourly": "uv_index,precipitation_probability",
        "forecast_days": 1, "timezone": "UTC"})
    hour = datetime.now(timezone.utc).hour
    return {
        "om_uv_index": r["hourly"]["uv_index"][hour],
        "om_rain_prob": r["hourly"]["precipitation_probability"][hour],
    }


def fetch_all():
    row = {"timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)}
    for fn in (fetch_openweather, fetch_aqicn, fetch_openmeteo):
        try:
            row.update(fn())
        except Exception as e:
            print(f"{fn.__name__} failed: {e}")
    return pd.DataFrame([row])


if __name__ == "__main__":
    print(fetch_all().T)