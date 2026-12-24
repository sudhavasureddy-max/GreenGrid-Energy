
import pandas as pd

results = [
    {
        "Experiment": "EXP-06",
        "Dataset": "cleaned_energy_predictions.csv",
        "Model": "Baseline",
        "Settings": "DummyRegressor, mean strategy",
        "MAE": 193.068,
        "RMSE": 221.320,
        "R2": -0.002
    },
    {
        "Experiment": "EXP-07",
        "Dataset": "cleaned_energy_predictions.csv",
        "Model": "Random Forest",
        "Settings": "n_estimators=100, max_depth=5, random_state=42",
        "MAE": 192.648,
        "RMSE": 222.725,
        "R2": -0.014
    }
]

df = pd.DataFrame(results)

df.to_csv(
    "output/experiment_log_predictions.csv",
    index=False
)

print("Experiment log saved successfully!")
print(df.to_string(index=False))
