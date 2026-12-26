
import requests
import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

base_dir = Path(__file__).resolve().parents[1]

tomorrow = datetime.now(
    ZoneInfo("Asia/Kolkata")
).date() + timedelta(days=1)

url = "https://api.open-meteo.com/v1/forecast"

params = {
    "latitude": 17.385,
    "longitude": 78.4867,
    "hourly": (
        "temperature_2m,"
        "cloud_cover,"
        "uv_index,"
        "shortwave_radiation"
    ),
    "start_date": tomorrow.isoformat(),
    "end_date": tomorrow.isoformat(),
    "timezone": "Asia/Kolkata"
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

weather = response.json()
hourly = weather["hourly"]

record = {
    "date": tomorrow.isoformat(),
    "temperature_c": sum(hourly["temperature_2m"]) / len(hourly["temperature_2m"]),
    "cloud_cover_pct": sum(hourly["cloud_cover"]) / len(hourly["cloud_cover"]),
    "uv_index": sum(hourly["uv_index"]) / len(hourly["uv_index"]),
    "solar_irradiance_wm2": sum(hourly["shortwave_radiation"]) / len(hourly["shortwave_radiation"]),
    "panel_output_kwh": None
}

output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "live_weather.csv"

pd.DataFrame([record]).to_csv(output_path, index=False)

print("Live weather forecast fetched successfully!")
print("Forecast date:", record["date"])
print("Temperature:", round(record["temperature_c"], 2), "C")
print("Cloud cover:", round(record["cloud_cover_pct"], 2), "%")
print("UV index:", round(record["uv_index"], 2))
print("Solar radiation:", round(record["solar_irradiance_wm2"], 2), "W/m2")
print("Saved to:", output_path)
