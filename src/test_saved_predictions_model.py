import joblib
import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

model_path = base_dir / "output" / "energy_predictions_model.pkl"

model = joblib.load(model_path)

sample_data = pd.DataFrame({
    "site_id": ["SITE-HYD-01"],
    "temperature_c": [28.0],
    "cloud_cover_pct": [25.0],
    "hour": [12],
    "month": [6],
    "day_of_week": [2]
})

prediction = model.predict(sample_data)

print("Saved model loaded successfully!")
print("Predicted solar generation:", round(prediction[0], 2), "kWh")