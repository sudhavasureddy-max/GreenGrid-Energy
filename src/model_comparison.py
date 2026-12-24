
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load cleaned dataset
df = pd.read_csv("output/cleaned_daily_forecasting.csv")

# Select input features and target
features = [
    "avg_temp_c",
    "peak_irradiance_wm2",
    "cloud_cover_avg_pct",
    "wind_avg_kmh"
]

X = df[features]
y = df["next_day_solar_kwh"]

# Chronological train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))

# Define regression models
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=3, random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=3, random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.05,
        max_depth=2, random_state=42
    )
}

# Train and evaluate models
results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

# Display results
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="MAE")

print("\nModel Comparison Results:")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "output/model_comparison_results.csv",
    index=False
)

print("\nModel comparison results saved successfully!")
