
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "output" / "models" / "weather_model_v1.joblib"
metadata_path = base_dir / "output" / "models" / "weather_model_v1_metadata.json"
data_path = base_dir / "output" / "weather_daily_forecasting.csv"
output_path = base_dir / "output" / "daily_prediction.csv"

model = joblib.load(model_path)
df = pd.read_csv(data_path)

features = [
    "temperature_c",
    "cloud_cover_pct",
    "uv_index",
    "solar_irradiance_wm2",
    "panel_output_kwh"
]

latest_weather = df[features].iloc[[-1]]
prediction = model.predict(latest_weather)[0]

result = pd.DataFrame([{
    "prediction_date": datetime.now().date().isoformat(),
    "model_version": "v1",
    "predicted_next_day_solar_kwh": round(float(prediction), 3)
}])

result.to_csv(output_path, index=False)

print("Daily prediction completed successfully!")
print("Model version: v1")
print("Predicted next-day solar generation:", round(prediction, 3), "kWh")
print("Saved to:", output_path)
