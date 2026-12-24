import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "data" / "greengrid_weather_solar.csv"
output_path = base_dir / "output" / "weather_daily_forecasting.csv"

df = pd.read_csv(data_path)

# Group hourly records into daily records
daily = df.groupby("date").agg({
    "temperature_c": "mean",
    "cloud_cover_pct": "mean",
    "uv_index": "mean",
    "solar_irradiance_wm2": "mean",
    "panel_output_kwh": "sum"
}).reset_index()

daily["date"] = pd.to_datetime(daily["date"])
daily = daily.sort_values("date").reset_index(drop=True)

# Create next-day solar generation target
daily["next_day_solar_kwh"] = daily["panel_output_kwh"].shift(-1)

# Remove the final row because it has no next-day target
daily = daily.dropna().reset_index(drop=True)

daily.to_csv(output_path, index=False)

print("Daily weather dataset created successfully!")
print("Dataset shape:", daily.shape)
print("\nFirst five rows:")
print(daily.head())
print("\nSaved to:", output_path)