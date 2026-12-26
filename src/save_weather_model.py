
import json
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime, timezone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
model_dir = base_dir / "output" / "models"

model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "weather_model_v3.joblib"
metadata_path = model_dir / "weather_model_v3_metadata.json"

df = pd.read_csv(data_path)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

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

validation_predictions = model.predict(X_validation)
test_predictions = model.predict(X_test)

validation_mae = mean_absolute_error(
    y_validation, validation_predictions
)

test_mae = mean_absolute_error(
    y_test, test_predictions
)

test_rmse = mean_squared_error(
    y_test, test_predictions
) ** 0.5

test_r2 = r2_score(y_test, test_predictions)

joblib.dump(model, model_path)

metadata = {
    "model_version": "v3",
    "model_name": "Linear Regression",
    "validation_mae": round(float(validation_mae), 4),
    "test_mae": round(float(test_mae), 4),
    "test_rmse": round(float(test_rmse), 4),
    "test_r2": round(float(test_r2), 4),
    "acceptance_target_mae_kwh": 0.5,
    "test_mae_below_target": bool(test_mae <= 0.5),
    "features": features,
    "target": target,
    "training_records": len(X_train),
    "validation_records": len(X_validation),
    "test_records": len(X_test),
    "created_at_utc": datetime.now(timezone.utc).isoformat()
}

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("Version 3 weather model saved successfully!")
print("Model: Linear Regression")
print("Validation MAE:", round(validation_mae, 4))
print("Test MAE:", round(test_mae, 4))
print("Test RMSE:", round(test_rmse, 4))
print("Test R2:", round(test_r2, 4))
print("Model file:", model_path)
print("Metadata file:", metadata_path)
