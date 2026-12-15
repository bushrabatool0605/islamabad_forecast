"""Fetch raw weather + air-quality data for Islamabad from 3 sources."""
import requests
import pandas as pd
from datetime import datetime, timezone
from config import LAT, LON, OPENWEATHER_KEY, AQICN_TOKEN


def fetch_openweather():
    w = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": LAT, "lon": LON, "appid": OPENWEATHER_KEY, "units": "metric"},
        timeout=15,
    ).json()
    p = requests.get(
        "https://api.openweathermap.org/data/2.5/air_pollution",
        params={"lat": LAT, "lon": LON, "appid": OPENWEATHER_KEY},
        timeout=15,
    ).json()
    return {
        "ow_temp": w["main"]["temp"],
        "ow_humidity": w["main"]["humidity"],
        "ow_wind_speed": w["wind"]["speed"],
        "ow_wind_deg": w["wind"].get("deg"),
        "ow_rain_1h": w.get("rain", {}).get("1h", 0.0),
        "ow_pm25": p["list"][0]["components"]["pm2_5"],
        "ow_pm10": p["list"][0]["components"]["pm10"],
    }


def fetch_aqicn():
    r = requests.get(
        f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
        params={"token": AQICN_TOKEN},
        timeout=15,
    ).json()
    return {"aqicn_aqi": r["data"]["aqi"]}


def fetch_openmeteo():
    """Free, no key. Gives UV index and rain probability (not in OpenWeather free plan)."""
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": LAT, "longitude": LON,
            "hourly": "uv_index,precipitation_probability",
            "forecast_days": 1, "timezone": "UTC",
        },
        timeout=15,
    ).json()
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
            print(f"{fn.__name__} failed: {e}")  # stays missing -> imputed later
    return pd.DataFrame([row])


if __name__ == "__main__":
    print(fetch_all().T)
