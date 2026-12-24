
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("output/cleaned_daily_forecasting.csv")

# Select features
features = [
    "avg_temp_c",
    "peak_irradiance_wm2",
    "cloud_cover_avg_pct",
    "wind_avg_kmh"
]

X = df[features]
y = df["next_day_solar_kwh"]

# Chronological split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Train best model
model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# Save trained model
joblib.dump(model, "output/best_solar_model.pkl")

print("Best model saved successfully!")
print("File: output/best_solar_model.pkl")
