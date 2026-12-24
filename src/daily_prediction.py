import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "output" / "best_weather_model.pkl"
data_path = base_dir / "output" / "weather_daily_forecasting.csv"
output_path = base_dir / "output" / "daily_prediction.csv"

# Load saved model
model = joblib.load(model_path)

# Load latest available weather data
df = pd.read_csv(data_path)

features = [
    "temperature_c",
    "cloud_cover_pct",
    "uv_index",
    "solar_irradiance_wm2"
]

latest_weather = df[features].iloc[[-1]]

# Predict next-day solar generation
prediction = model.predict(latest_weather)[0]

result = pd.DataFrame([{
    "prediction_date": datetime.now().strftime("%Y-%m-%d"),
    "predicted_next_day_solar_kwh": round(prediction, 3)
}])

result.to_csv(output_path, index=False)

print("Daily prediction completed successfully!")
print("Predicted next-day solar generation:", round(prediction, 3), "kWh")
print("Saved to:", output_path)