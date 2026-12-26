
import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
output_dir = base_dir / "output"
report_path = output_dir / "weather_test_evaluation.json"
chart_path = output_dir / "weather_residual_plot.png"

df = pd.read_csv(data_path)

features = [
    "temperature_c",
    "cloud_cover_pct",
    "uv_index",
    "solar_irradiance_wm2"
]

target = "target_solar_kwh"

X = df[features]
y = df[target]

train_end = int(len(df) * 0.6)
validation_end = int(len(df) * 0.8)

X_train = X.iloc[:train_end]
X_validation = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_train = y.iloc[:train_end]
y_validation = y.iloc[train_end:validation_end]
y_test = y.iloc[validation_end:]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

model.fit(X_train, y_train)

validation_mae = mean_absolute_error(
    y_validation, model.predict(X_validation)
)

predictions = model.predict(X_test)
residuals = y_test.to_numpy() - predictions

results = {
    "model": "Linear Regression",
    "model_version": "v2",
    "training_records": len(X_train),
    "validation_records": len(X_validation),
    "test_records": len(X_test),
    "validation_mae": round(float(validation_mae), 6),
    "test_mae": round(float(mean_absolute_error(y_test, predictions)), 6),
    "test_rmse": round(float(mean_squared_error(y_test, predictions) ** 0.5), 6),
    "test_r2": round(float(r2_score(y_test, predictions)), 6),
    "acceptance_target_mae_kwh": 0.5,
    "test_mae_below_target": bool(mean_absolute_error(y_test, predictions) <= 0.5)
}

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

plt.figure(figsize=(9, 5))
plt.scatter(predictions, residuals)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Solar Generation (kWh)")
plt.ylabel("Residual (kWh)")
plt.title("Weather Model v2 - Test Residual Plot")
plt.tight_layout()
plt.savefig(chart_path, dpi=300)
plt.close()

print("Test evaluation completed successfully!")
print("Test MAE:", results["test_mae"])
print("Test RMSE:", results["test_rmse"])
print("Test R2:", results["test_r2"])
print("Residual chart saved:", chart_path)
print("Evaluation report saved:", report_path)
