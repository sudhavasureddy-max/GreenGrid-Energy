
import pandas as pd
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "cleaned_energy_predictions.csv"
model_path = base_dir / "output" / "energy_predictions_model.pkl"

df = pd.read_csv(data_path)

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
y_train = y.iloc[:split_index]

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

joblib.dump(model, model_path)

print("Model saved successfully!")
print("File:", model_path)
