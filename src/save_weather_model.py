
import json
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime, timezone
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
model_dir = base_dir / "output" / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "weather_model_v1.joblib"
metadata_path = model_dir / "weather_model_v1_metadata.json"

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

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_validation = X.iloc[train_end:validation_end]
y_validation = y.iloc[train_end:validation_end]

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),
    "Decision Tree Depth 2": DecisionTreeRegressor(max_depth=2, random_state=42),
    "Decision Tree Depth 3": DecisionTreeRegressor(max_depth=3, random_state=42),
    "Decision Tree Depth 4": DecisionTreeRegressor(max_depth=4, random_state=42),
    "Decision Tree Depth 5": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
}

best_name = None
best_model = None
best_mae = float("inf")

for name, candidate in models.items():
    model = clone(candidate)
    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)
    validation_mae = mean_absolute_error(y_validation, predictions)

    if validation_mae < best_mae:
        best_mae = validation_mae
        best_name = name
        best_model = model

joblib.dump(best_model, model_path)

metadata = {
    "model_version": "v1",
    "model_name": best_name,
    "validation_mae": round(float(best_mae), 4),
    "features": features,
    "target": target,
    "training_records": len(X_train),
    "validation_records": len(X_validation),
    "created_at_utc": datetime.now(timezone.utc).isoformat()
}

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("Versioned weather model saved successfully!")
print("Selected model:", best_name)
print("Validation MAE:", round(best_mae, 4))
print("Model file:", model_path)
print("Metadata file:", metadata_path)
