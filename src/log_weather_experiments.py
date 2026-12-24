import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

results = [
    {
        "Experiment": "EXP-08",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Linear Regression",
        "Settings": "StandardScaler, default settings",
        "MAE": 0.6123,
        "RMSE": 0.6883,
        "R2": -0.0399
    },
    {
        "Experiment": "EXP-09",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Ridge Regression",
        "Settings": "StandardScaler, alpha=1.0",
        "MAE": 0.6039,
        "RMSE": 0.6788,
        "R2": -0.0113
    },
    {
        "Experiment": "EXP-10",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Decision Tree",
        "Settings": "max_depth=3, random_state=42",
        "MAE": 0.8022,
        "RMSE": 1.0409,
        "R2": -1.3781
    },
    {
        "Experiment": "EXP-11",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Random Forest",
        "Settings": "n_estimators=100, max_depth=3, random_state=42",
        "MAE": 0.6719,
        "RMSE": 0.7980,
        "R2": -0.3978
    }
]

df = pd.DataFrame(results)

output_path = base_dir / "output" / "weather_experiment_log.csv"

df.to_csv(output_path, index=False)

print("Weather experiment log saved successfully!")
print(df.to_string(index=False))
print("\nFile:", output_path)