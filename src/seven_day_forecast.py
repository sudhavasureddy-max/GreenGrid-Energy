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
    "solar_irradiance_wm2"
]

# Load saved model
model = joblib.load(model_path)

# Select the latest 7 available weather records
latest_weather = df[features].tail(7)

predictions = model.predict(latest_weather)

forecast = pd.DataFrame({
    "Day": range(1, 8),
    "Predicted_Solar_kWh": predictions
})

print("Seven-Day Forecast")
print(forecast.to_string(index=False))

# Create forecast chart
plt.figure(figsize=(9, 5))

plt.plot(
    forecast["Day"],
    forecast["Predicted_Solar_kWh"],
    marker="o"
)

plt.xlabel("Forecast Day")
plt.ylabel("Predicted Solar Generation (kWh)")
plt.title("Seven-Day Solar Energy Forecast")
plt.xticks(range(1, 8))
plt.grid(True)

plt.tight_layout()
plt.savefig(chart_path)
plt.show()

print("\nSeven-day forecast chart saved!")
print("File:", chart_path)