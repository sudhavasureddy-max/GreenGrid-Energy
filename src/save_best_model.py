
import pandas as pd
import joblib
from pathlib import Path

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]

data_path = BASE_DIR / "output" / "cleaned_daily_forecasting.csv"

df = pd.read_csv(data_path)

features = [
    "avg_temp_c",
    "peak_irradiance_wm2",
    "cloud_cover_avg_pct",
    "wind_avg_kmh"
]

X = df[features]
y = df["next_day_solar_kwh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

output_dir = BASE_DIR / "output"
output_dir.mkdir(exist_ok=True)

model_path = output_dir / "best_solar_model.pkl"

joblib.dump(model, model_path)

print("Best model saved successfully!")
print("Model: Decision Tree Regressor")
print("Features:", features)
print("File:", model_path)
