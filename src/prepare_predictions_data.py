
import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "data" / "greengrid_weather_solar.csv"
output_path = base_dir / "output" / "weather_daily_forecasting.csv"

df = pd.read_csv(data_path)

daily = df.groupby("date").agg({
    "temperature_c": "mean",
    "cloud_cover_pct": "mean",
    "uv_index": "mean",
    "solar_irradiance_wm2": "mean",
    "panel_output_kwh": "sum"
}).reset_index()

daily["date"] = pd.to_datetime(daily["date"])

daily = daily.sort_values("date").reset_index(drop=True)

daily = daily.rename(columns={
    "panel_output_kwh": "target_solar_kwh"
})

daily["target_date"] = daily["date"]

daily = daily.dropna().reset_index(drop=True)

output_path.parent.mkdir(parents=True, exist_ok=True)

daily.to_csv(output_path, index=False)

print("Daily solar forecasting dataset created successfully!")
print("Records:", len(daily))
print("Columns:", daily.columns.tolist())
print("\nFirst 5 records:")
print(daily.head().to_string(index=False))
print("\nSaved to:", output_path)