
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
model_path = base_dir / "output" / "best_weather_model.pkl"
chart_path = base_dir / "output" / "seven_day_forecast.png"

df = pd.read_csv(data_path)

features = [
    "temperature_c",
    "cloud_cover_pct",
    "uv_index",
    "solar_irradiance_wm2",
    "panel_output_kwh"
]

model = joblib.load(model_path)

latest_weather = df[features].tail(7)

predictions = model.predict(latest_weather)

forecast = pd.DataFrame({
    "Day": range(1, 8),
    "Predicted_Solar_kWh": predictions
})

print("Seven-Day Prediction (Historical Data-Based)")
print("Model: Decision Tree")
print("Max depth: 2")
print(forecast.to_string(index=False))

plt.figure(figsize=(9, 5))

plt.plot(
    forecast["Day"],
    forecast["Predicted_Solar_kWh"],
    marker="o"
)

plt.xlabel("Historical Record (Day)")
plt.ylabel("Predicted Solar Generation (kWh)")
plt.title("Seven-Day Historical Solar Prediction - Decision Tree")
plt.xticks(range(1, 8))
plt.grid(True)

plt.tight_layout()
plt.savefig(chart_path)
plt.show()

print("\nSeven-day prediction chart saved!")
print("File:", chart_path)
