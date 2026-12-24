
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Load cleaned dataset
df = pd.read_csv("output/cleaned_daily_forecasting.csv")

# Select features and target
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

# Load saved model
model = joblib.load("output/best_solar_model.pkl")

# Generate predictions
predictions = model.predict(X_test)

# Calculate residuals
residuals = y_test - predictions

# Calculate MAE
mae = mean_absolute_error(y_test, predictions)

print("Residual Analysis")
print("-----------------")
print("Test MAE:", round(mae, 4))
print("Mean Residual:", round(residuals.mean(), 4))

# Create residual plot
plt.figure(figsize=(8, 5))

plt.scatter(predictions, residuals)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Solar Energy (kWh)")
plt.ylabel("Residuals (kWh)")
plt.title("Residual Analysis - Decision Tree Model")

plt.tight_layout()

# Save chart
plt.savefig("output/residual_analysis.png")

plt.show()

print("\nResidual chart saved successfully!")
print("File: output/residual_analysis.png")
