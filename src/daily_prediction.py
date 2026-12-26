

import json
import pandas as pd
import joblib

from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "output" / "models" / "weather_model_v5.joblib"
metadata_path = base_dir / "output" / "models" / "weather_model_v5_metadata.json"
weather_path = base_dir / "output" / "live_weather.csv"
output_path = base_dir / "output" / "daily_prediction.csv"

model = joblib.load(model_path)

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

weather = pd.read_csv(weather_path)

features = metadata["features"]

missing_features = [column for column in features if column not in weather.columns]

if missing_features:
    raise ValueError(f"Missing weather features: {missing_features}")

X_live = weather[features]

if X_live.isnull().any().any():
    raise ValueError("Live weather data contains missing values.")

prediction = model.predict(X_live)[0]

forecast_date = weather.iloc[0]["date"]

result = pd.DataFrame([{
    "forecast_date": forecast_date,
    "target": metadata["target"],
    "model_version": metadata["model_version"],
    "selected_model": metadata["selected_model"],
    "predicted_solar_kwh": round(float(prediction), 3)
}])

output_path.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output_path, index=False)

print("Daily solar prediction completed successfully!")
print("Model version:", metadata["model_version"])
print("Selected model:", metadata["selected_model"])
print("Forecast date:", forecast_date)
print("Predicted solar generation:", round(float(prediction), 3), "kWh")
print("Saved to:", output_path)
