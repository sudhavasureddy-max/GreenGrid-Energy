import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_daily_forecasting.csv"
model_path = base_dir / "output" / "best_weather_model.pkl"

df = pd.read_csv(data_path)

features = [
    "temperature_c",
    "cloud_cover_pct",
    "uv_index",
    "solar_irradiance_wm2"
]

target = "next_day_solar_kwh"

X = df[features]
y = df[target]

# Use the first 80% for training
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])

model.fit(X_train, y_train)

joblib.dump(model, model_path)

print("Best weather model saved successfully!")
print("Model: Ridge Regression")
print("File:", model_path)