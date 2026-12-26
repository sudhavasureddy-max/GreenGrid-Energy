
import os
import requests
import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

base_dir = Path(__file__).resolve().parents[1]

load_dotenv(base_dir / ".env")

api_key = os.getenv("OPENWEATHERMAP_API_KEY")

if not api_key:
    raise ValueError("OpenWeatherMap API key not found in .env")

timezone = ZoneInfo("Asia/Kolkata")

tomorrow = datetime.now(timezone).date() + timedelta(days=1)
forecast_date = tomorrow.isoformat()

openweather_url = "https://api.openweathermap.org/data/2.5/forecast"

openweather_params = {
    "lat": 17.385,
    "lon": 78.4867,
    "appid": api_key,
    "units": "metric"
}

openweather_response = requests.get(
    openweather_url,
    params=openweather_params,
    timeout=30
)

openweather_response.raise_for_status()

openweather_data = openweather_response.json()

tomorrow_forecasts = []

for item in openweather_data["list"]:
    forecast_time = datetime.fromtimestamp(
        item["dt"],
        timezone
    )

    if forecast_time.date() == tomorrow:
        tomorrow_forecasts.append(item)

if not tomorrow_forecasts:
    raise ValueError("OpenWeatherMap has no forecast for tomorrow")

temperature = sum(
    item["main"]["temp"] for item in tomorrow_forecasts
) / len(tomorrow_forecasts)

cloud_cover = sum(
    item["clouds"]["all"] for item in tomorrow_forecasts
) / len(tomorrow_forecasts)

openmeteo_url = "https://api.open-meteo.com/v1/forecast"

openmeteo_params = {
    "latitude": 17.385,
    "longitude": 78.4867,
    "hourly": "uv_index,shortwave_radiation",
    "start_date": forecast_date,
    "end_date": forecast_date,
    "timezone": "Asia/Kolkata"
}

openmeteo_response = requests.get(
    openmeteo_url,
    params=openmeteo_params,
    timeout=30
)

openmeteo_response.raise_for_status()

openmeteo_data = openmeteo_response.json()
hourly = openmeteo_data["hourly"]

uv_values = hourly["uv_index"]
radiation_values = hourly["shortwave_radiation"]

if not uv_values or not radiation_values:
    raise ValueError("Open-Meteo forecast data is missing")

uv_index = sum(uv_values) / len(uv_values)

solar_radiation = sum(
    radiation_values
) / len(radiation_values)

record = {
    "date": forecast_date,
    "temperature_c": temperature,
    "cloud_cover_pct": cloud_cover,
    "uv_index": uv_index,
    "solar_irradiance_wm2": solar_radiation,
    "panel_output_kwh": None
}

output_dir = base_dir / "output"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "live_weather.csv"

pd.DataFrame([record]).to_csv(output_path, index=False)

print("Live weather forecast fetched successfully!")
print("OpenWeatherMap: Temperature and cloud cover")
print("Open-Meteo: UV index and solar radiation")
print("Forecast date:", forecast_date)
print("Temperature:", round(temperature, 2), "C")
print("Cloud cover:", round(cloud_cover, 2), "%")
print("UV index:", round(uv_index, 2))
print("Solar radiation:", round(solar_radiation, 2), "W/m2")
print("Saved to:", output_path)
