import os
from dotenv import load_dotenv

load_dotenv()

CITY = "Islamabad"
LAT, LON = 33.6844, 73.0479

OPENWEATHER_KEY = os.getenv("OPENWEATHER_KEY")
AQICN_TOKEN = os.getenv("AQICN_TOKEN")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

TARGETS = ["aqi", "temperature", "precipitation", "rain_prob", "humidity", "uv_index", "wind_speed", "wind_direction"]
HORIZON_HOURS = 24
