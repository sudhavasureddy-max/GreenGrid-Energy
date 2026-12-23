import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[1]

file_path = BASE_DIR / "output" / "cleaned_daily_forecasting.csv"

df = pd.read_csv(file_path)

X = df[
    [
        "avg_temp_c",
        "peak_irradiance_wm2",
        "cloud_cover_avg_pct",
        "wind_avg_kmh"
    ]
]

y = df["next_day_solar_kwh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("regression", LinearRegression())
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

results = pd.DataFrame({
    "Actual Solar Output": y_test.values,
    "Predicted Solar Output": predictions
})

output_path = BASE_DIR / "output" / "baseline_predictions.csv"
results.to_csv(output_path, index=False)

print("\nBaseline predictions saved successfully!")
print("Saved at:", output_path)