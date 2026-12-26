
import pandas as pd
import json
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = Path(__file__).resolve().parents[1]
data_path = base_dir / "output" / "weather_daily_forecasting.csv"
output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)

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

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),
    "Decision Tree Depth 2": DecisionTreeRegressor(
        max_depth=2, random_state=42
    ),
    "Decision Tree Depth 3": DecisionTreeRegressor(
        max_depth=3, random_state=42
    ),
    "Decision Tree Depth 4": DecisionTreeRegressor(
        max_depth=4, random_state=42
    ),
    "Decision Tree Depth 5": DecisionTreeRegressor(
        max_depth=5, random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=3,
        random_state=42
    )
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)
    rmse = mean_squared_error(y_validation, predictions) ** 0.5
    r2 = r2_score(y_validation, predictions)

    results.append({
        "Model": name,
        "Validation_MAE": mae,
        "Validation_RMSE": rmse,
        "Validation_R2": r2
    })

    print("\nModel:", name)
    print("Validation MAE:", round(mae, 4))
    print("Validation RMSE:", round(rmse, 4))
    print("Validation R2:", round(r2, 4))

results_df = pd.DataFrame(results)

best_index = results_df["Validation_MAE"].idxmin()
best_name = results_df.loc[best_index, "Model"]
best_model = models[best_name]

test_predictions = best_model.predict(X_test)

test_mae = mean_absolute_error(y_test, test_predictions)
test_rmse = mean_squared_error(y_test, test_predictions) ** 0.5
test_r2 = r2_score(y_test, test_predictions)

print("\nFINAL UNTOUCHED TEST RESULTS")
print("Selected model:", best_name)
print("Test MAE:", round(test_mae, 4))
print("Test RMSE:", round(test_rmse, 4))
print("Test R2:", round(test_r2, 4))

results_df["Selected_Model"] = results_df["Model"] == best_name
results_df.to_csv(output_dir / "weather_model_results.csv", index=False)

test_output = pd.DataFrame({
    "actual_solar_kwh": y_test.values,
    "predicted_solar_kwh": test_predictions,
    "residual_kwh": y_test.values - test_predictions
})

test_output.to_csv(output_dir / "weather_test_predictions.csv", index=False)

summary = {
    "target": target,
    "features": features,
    "training_records": len(X_train),
    "validation_records": len(X_validation),
    "test_records": len(X_test),
    "selected_model": best_name,
    "selection_method": "Lowest validation MAE",
    "validation_mae": float(results_df.loc[best_index, "Validation_MAE"]),
    "test_mae": float(test_mae),
    "test_rmse": float(test_rmse),
    "test_r2": float(test_r2),
    "acceptance_threshold_kwh": 0.5,
    "acceptance_passed": bool(test_mae <= 0.5)
}

with open(output_dir / "weather_experiment_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

models_dir = output_dir / "models"
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / "weather_model_v4.joblib"
metadata_path = models_dir / "weather_model_v4_metadata.json"

joblib.dump(best_model, model_path)

metadata = {
    "model_version": "v4",
    "target": target,
    "features": features,
    "selected_model": best_name,
    "validation_mae": float(results_df.loc[best_index, "Validation_MAE"]),
    "test_mae": float(test_mae),
    "acceptance_threshold_kwh": 0.5,
    "acceptance_passed": bool(test_mae <= 0.5),
    "training_records": len(X_train)
}

with open(metadata_path, "w") as file:
    json.dump(metadata, file, indent=4)

print("\nExperiment files saved successfully!")
print("Model results:", output_dir / "weather_model_results.csv")
print("Test predictions:", output_dir / "weather_test_predictions.csv")
print("Experiment summary:", output_dir / "weather_experiment_summary.json")
print("Versioned model saved:", model_path)
print("Model metadata saved:", metadata_path)
