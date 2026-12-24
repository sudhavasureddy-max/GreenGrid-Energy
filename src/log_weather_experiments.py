
import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

experiments = [
    {
        "Experiment": "EXP-08",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Linear Regression",
        "Settings": "StandardScaler, 4 features",
        "MAE": 0.6123,
        "RMSE": 0.6883,
        "R2": -0.0399
    },
    {
        "Experiment": "EXP-09",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Ridge Regression",
        "Settings": "StandardScaler, alpha=1.0, 4 features",
        "MAE": 0.6039,
        "RMSE": 0.6788,
        "R2": -0.0113
    },
    {
        "Experiment": "EXP-10",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Decision Tree",
        "Settings": "max_depth=3, 4 features",
        "MAE": 0.8022,
        "RMSE": 1.0409,
        "R2": -1.3781
    },
    {
        "Experiment": "EXP-11",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Random Forest",
        "Settings": "n_estimators=100, max_depth=3, 4 features",
        "MAE": 0.6719,
        "RMSE": 0.7980,
        "R2": -0.3978
    },
    {
        "Experiment": "EXP-12",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Decision Tree",
        "Settings": "max_depth=3, 5 features",
        "MAE": 0.5599,
        "RMSE": 0.6486,
        "R2": 0.0766
    },
    {
        "Experiment": "EXP-13",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Decision Tree",
        "Settings": "max_depth=2, 5 features",
        "MAE": 0.4969,
        "RMSE": 0.5933,
        "R2": 0.2272
    },
    {
        "Experiment": "EXP-14",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Decision Tree",
        "Settings": "max_depth=4, 5 features",
        "MAE": 0.5420,
        "RMSE": 0.6273,
        "R2": 0.1362
    },
    {
        "Experiment": "EXP-15",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": "Decision Tree",
        "Settings": "max_depth=5, 5 features",
        "MAE": 0.5368,
        "RMSE": 0.6195,
        "R2": 0.1576
    }
]

df = pd.DataFrame(experiments)

output_path = base_dir / "output" / "weather_experiment_log.csv"
df.to_csv(output_path, index=False)

print("Weather experiment log updated successfully!")
print(df.to_string(index=False))
print("\nSaved at:", output_path)
