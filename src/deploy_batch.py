
import pandas as pd
import joblib
import json

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
model_path = base_dir / "output" / "models" / "weather_model_v5.joblib"
metadata_path = base_dir / "output" / "models" / "weather_model_v5_metadata.json"
output_path = base_dir / "output" / "deployment_10_sample_predictions.csv"

features = [
    "temperature_c",
    "cloud_cover_pct",
    "uv_index",
    "solar_irradiance_wm2"
]

df = pd.read_csv(data_path)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

validation_end = int(len(df) * 0.8)

held_out_samples = df.iloc[validation_end:validation_end + 10].copy()

if len(held_out_samples) != 10:
    raise ValueError("Could not find 10 held-out test samples.")

model = joblib.load(model_path)

with open(metadata_path, "r") as file:
    metadata = json.load(file)

X = held_out_samples[features]
predictions = model.predict(X)

results = pd.DataFrame({
    "date": held_out_samples["date"],
    "target_date": held_out_samples["target_date"],
    "actual_solar_kwh": held_out_samples["target_solar_kwh"],
    "predicted_solar_kwh": predictions
})

results["residual_kwh"] = (
    results["actual_solar_kwh"] - results["predicted_solar_kwh"]
)

results["absolute_error_kwh"] = results["residual_kwh"].abs()

results.to_csv(output_path, index=False)

mae = mean_absolute_error(
    results["actual_solar_kwh"],
    results["predicted_solar_kwh"]
)

rmse = mean_squared_error(
    results["actual_solar_kwh"],
    results["predicted_solar_kwh"]
) ** 0.5

r2 = r2_score(
    results["actual_solar_kwh"],
    results["predicted_solar_kwh"]
)

print("GreenGrid Energy Batch Deployment")
print("---------------------------------")
print("Model version:", metadata["model_version"])
print("Selected model:", metadata["selected_model"])
print("Sample type: Held-out test samples")
print("Number of predictions:", len(results))
print("\nPrediction results:")
print(results.to_string(index=False))
print("\nDeployment Evaluation")
print("MAE:", round(mae, 4), "kWh")
print("RMSE:", round(rmse, 4), "kWh")
print("R2:", round(r2, 4))
print("\nDeployment completed successfully!")
print("Saved results:", output_path)
