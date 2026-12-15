# Islamabad Weather & Air Quality Forecasting

24-hour forecasts for AQI, temperature, precipitation, humidity, UV index and wind
using a serverless ML pipeline (Hopsworks + GitHub Actions) with a LangGraph agent layer
and a Streamlit dashboard.

## Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env       # then fill in your keys
cd src && python fetch.py
```

## Structure
| Folder | Purpose |
|---|---|
| src/ | config, fetching, features, backfill, training, explainability, logging |
| agents/ | LangGraph agents (forecast, alert, report, drift) |
| app/ | Streamlit dashboard |
| scripts/ | entry points run by GitHub Actions |
| notebooks/ | EDA |
| .github/workflows/ | CI/CD |
