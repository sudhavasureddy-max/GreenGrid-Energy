
import requests
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json

from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "output" / "models" / "weather_model_v4.joblib"
metadata_path = base_dir / "output" / "models" / "weather_model_v4_metadata.json"
csv_path = base_dir / "output" / "seven_day_forecast.csv"
chart_path = base_dir / "output" / "seven_day_forecast.png"

model = joblib.load(model_path)

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
start_date = today + timedelta(days=1)
end_date = today + timedelta(days=7)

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
    "start_date": start_date.isoformat(),
    "end_date": end_date.isoformat(),
    "timezone": "Asia/Kolkata"
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

weather = response.json()
hourly = weather["hourly"]

forecast_rows = []

for forecast_date in sorted(set(
    timestamp[:10] for timestamp in hourly["time"]
)):
    date_hours = [
        j for j, timestamp in enumerate(hourly["time"])
        if timestamp.startswith(forecast_date)
    ]

    if not date_hours:
        raise ValueError(f"No hourly weather data for {forecast_date}")

    record = {
        "date": forecast_date,
        "temperature_c": sum(hourly["temperature_2m"][j] for j in date_hours) / len(date_hours),
        "cloud_cover_pct": sum(hourly["cloud_cover"][j] for j in date_hours) / len(date_hours),
        "uv_index": sum(hourly["uv_index"][j] for j in date_hours) / len(date_hours),
        "solar_irradiance_wm2": sum(hourly["shortwave_radiation"][j] for j in date_hours) / len(date_hours)
    }

    forecast_rows.append(record)

weather_df = pd.DataFrame(forecast_rows)

features = metadata["features"]
X_forecast = weather_df[features]

if X_forecast.isnull().any().any():
    raise ValueError("Weather forecast contains missing values.")

predictions = model.predict(X_forecast)

weather_df["model_version"] = metadata["model_version"]
weather_df["predicted_solar_kwh"] = predictions.round(3)

csv_path.parent.mkdir(parents=True, exist_ok=True)

weather_df.to_csv(csv_path, index=False)

plt.figure(figsize=(10, 5))

plt.plot(
    weather_df["date"],
    weather_df["predicted_solar_kwh"],
    marker="o"
)

plt.xlabel("Forecast Date")
plt.ylabel("Predicted Solar Generation (kWh)")
plt.title("Seven-Day Next-Day Solar Forecast - Model v4")
plt.xticks(rotation=30)
plt.grid(True)

plt.tight_layout()
plt.savefig(chart_path, dpi=300)
plt.close()

print("Seven-day next-day forecast completed successfully!")
print("Model version:", metadata["model_version"])
print("\nForecast results:")
print(weather_df[["date", "predicted_solar_kwh"]].to_string(index=False))
print("\nCSV saved:", csv_path)
print("Chart saved:", chart_path)
