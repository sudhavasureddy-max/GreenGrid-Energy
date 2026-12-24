
import joblib
import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "output" / "best_weather_model.pkl"

model = joblib.load(model_path)

# Sample weather data with all five features
sample_data = pd.DataFrame({
    "temperature_c": [25.0],
    "cloud_cover_pct": [30.0],
    "uv_index": [3.0],
    "solar_irradiance_wm2": [250.0],
    "panel_output_kwh": [9.5]
})

prediction = model.predict(sample_data)

print("Weather model loaded successfully!")
print("Model: Decision Tree")
print("Max depth: 2")
print("Predicted next-day solar generation:",
      round(prediction[0], 3), "kWh")
