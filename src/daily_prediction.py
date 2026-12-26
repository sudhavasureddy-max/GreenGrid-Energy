
import json
import pandas as pd
import joblib

from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "output" / "models" / "weather_model_v3.joblib"
metadata_path = base_dir / "output" / "models" / "weather_model_v3_metadata.json"
weather_path = base_dir / "output" / "live_weather.csv"
output_path = base_dir / "output" / "daily_prediction.csv"

model = joblib.load(model_path)

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

weather = pd.read_csv(weather_path)

features = metadata["features"]

X_live = weather[features]

if X_live.isnull().any().any():
    raise ValueError("Live weather data contains missing values.")

prediction = model.predict(X_live)[0]

prediction_date = weather.iloc[0]["date"]

result = pd.DataFrame([{
    "prediction_date": prediction_date,
    "model_version": metadata["model_version"],
    "model_name": metadata["model_name"],
    "predicted_solar_kwh": round(float(prediction), 3)
}])

output_path.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output_path, index=False)

print("Daily prediction completed successfully!")
print("Model version:", metadata["model_version"])
print("Forecast date:", prediction_date)
print("Predicted solar generation:", round(float(prediction), 3), "kWh")
print("Saved to:", output_path)
