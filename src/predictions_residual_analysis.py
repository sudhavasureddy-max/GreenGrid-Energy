
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("output/cleaned_energy_predictions.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

features = [
    "site_id",
    "temperature_c",
    "cloud_cover_pct",
    "hour",
    "month",
    "day_of_week"
]

X = df[features]
y = df["solar_generation_kwh"]

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

preprocessor = ColumnTransformer(
    transformers=[
        ("site", OneHotEncoder(handle_unknown="ignore"), ["site_id"])
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    ))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

residuals = y_test - predictions

print("Residual Analysis")
print("-----------------")
print("Test MAE:", round(mean_absolute_error(y_test, predictions), 3))
print("Mean Residual:", round(residuals.mean(), 3))

plt.figure(figsize=(8, 5))
plt.scatter(predictions, residuals)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Solar Generation (kWh)")
plt.ylabel("Residuals (kWh)")
plt.title("Random Forest Residual Analysis")
plt.tight_layout()

plt.savefig("output/predictions_residual_analysis.png")
plt.close()

print("\nResidual chart saved successfully!")
print("File: output/predictions_residual_analysis.png")
