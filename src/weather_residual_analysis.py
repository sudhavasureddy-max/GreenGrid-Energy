
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
model_path = base_dir / "output" / "models" / "weather_model_v1.joblib"
chart_path = base_dir / "output" / "weather_residual_analysis.png"

df = pd.read_csv(data_path)

features = [
    "temperature_c",
    "cloud_cover_pct",
    "uv_index",
    "solar_irradiance_wm2",
    "panel_output_kwh"
]

target = "next_day_solar_kwh"

X = df[features]
y = df[target]

train_end = int(len(df) * 0.6)
validation_end = int(len(df) * 0.8)

X_test = X.iloc[validation_end:]
y_test = y.iloc[validation_end:]

model = joblib.load(model_path)
predictions = model.predict(X_test)

residuals = y_test - predictions

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("Weather Model Final Test Residual Analysis")
print("------------------------------------------")
print("Model: Random Forest v1")
print("Training records:", train_end)
print("Validation records:", validation_end - train_end)
print("Test records:", len(X_test))
print("Test MAE:", round(mae, 4))
print("Test RMSE:", round(rmse, 4))
print("Test R2 Score:", round(r2, 4))
print("Mean Residual:", round(residuals.mean(), 4))

plt.figure(figsize=(8, 5))
plt.scatter(predictions, residuals)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Solar Generation (kWh)")
plt.ylabel("Residuals (kWh)")
plt.title("Random Forest v1 - Test Residual Analysis")
plt.tight_layout()
plt.savefig(chart_path)
plt.close()

print("\nResidual chart saved successfully!")
print("File:", chart_path)
