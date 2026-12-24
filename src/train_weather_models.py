
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"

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
        max_depth=2,
        random_state=42
    ),
    "Decision Tree Depth 3": DecisionTreeRegressor(
        max_depth=3,
        random_state=42
    ),
    "Decision Tree Depth 4": DecisionTreeRegressor(
        max_depth=4,
        random_state=42
    ),
    "Decision Tree Depth 5": DecisionTreeRegressor(
        max_depth=5,
        random_state=42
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

    validation_predictions = model.predict(X_validation)

    validation_mae = mean_absolute_error(
        y_validation, validation_predictions
    )

    validation_rmse = mean_squared_error(
        y_validation, validation_predictions
    ) ** 0.5

    validation_r2 = r2_score(
        y_validation, validation_predictions
    )

    results.append({
        "Model": name,
        "Validation_MAE": validation_mae,
        "Validation_RMSE": validation_rmse,
        "Validation_R2": validation_r2
    })

    print("\nModel:", name)
    print("Validation MAE:", round(validation_mae, 4))
    print("Validation RMSE:", round(validation_rmse, 4))
    print("Validation R2:", round(validation_r2, 4))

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

results_path = base_dir / "output" / "weather_model_results.csv"
results_df.to_csv(results_path, index=False)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_validation))
print("Test records:", len(X_test))
print("Results saved to:", results_path)
