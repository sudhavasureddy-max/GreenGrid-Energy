
import json
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
model_path = base_dir / "output" / "models" / "weather_model_v3.joblib"
metadata_path = base_dir / "output" / "models" / "weather_model_v3_metadata.json"

output_dir = base_dir / "output"
report_path = output_dir / "weather_test_evaluation.json"
chart_path = output_dir / "weather_residual_plot.png"

df = pd.read_csv(data_path)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

model = joblib.load(model_path)

features = metadata["features"]
target = metadata["target"]

X = df[features]
y = df[target]

train_end = int(len(df) * 0.6)
validation_end = int(len(df) * 0.8)

X_test = X.iloc[validation_end:]
y_test = y.iloc[validation_end:]

predictions = model.predict(X_test)
residuals = y_test.to_numpy() - predictions

test_mae = mean_absolute_error(y_test, predictions)
test_rmse = mean_squared_error(y_test, predictions) ** 0.5
test_r2 = r2_score(y_test, predictions)

results = {
    "model": metadata["model_name"],
    "model_version": metadata["model_version"],
    "training_records": train_end,
    "validation_records": validation_end - train_end,
    "test_records": len(X_test),
    "test_mae": round(float(test_mae), 6),
    "test_rmse": round(float(test_rmse), 6),
    "test_r2": round(float(test_r2), 6),
    "acceptance_target_mae_kwh": 0.5,
    "test_mae_below_target": bool(test_mae <= 0.5)
}

output_dir.mkdir(parents=True, exist_ok=True)

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

plt.figure(figsize=(9, 5))
plt.scatter(predictions, residuals)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Solar Generation (kWh)")
plt.ylabel("Residual (kWh)")
plt.title("Weather Model v3 - Test Residual Plot")
plt.tight_layout()
plt.savefig(chart_path, dpi=300)
plt.close()

print("Test evaluation completed successfully!")
print("Model version:", metadata["model_version"])
print("Test records:", len(X_test))
print("Test MAE:", results["test_mae"])
print("Test RMSE:", results["test_rmse"])
print("Test R2:", results["test_r2"])
print("Acceptance target passed:", results["test_mae_below_target"])
print("Residual chart saved:", chart_path)
print("Evaluation report saved:", report_path)
