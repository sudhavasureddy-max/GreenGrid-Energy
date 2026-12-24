
import pandas as pd

# Experiment results
experiments = [
    {
        "Experiment": "EXP-01",
        "Dataset": "cleaned_daily_forecasting.csv",
        "Model": "Linear Regression",
        "Settings": "StandardScaler, default settings",
        "MAE": 0.605939,
        "RMSE": 0.682902,
        "R2": -0.026950
    },
    {
        "Experiment": "EXP-02",
        "Dataset": "cleaned_daily_forecasting.csv",
        "Model": "Ridge Regression",
        "Settings": "StandardScaler, alpha=1.0",
        "MAE": 0.605952,
        "RMSE": 0.682885,
        "R2": -0.026899
    },
    {
        "Experiment": "EXP-03",
        "Dataset": "cleaned_daily_forecasting.csv",
        "Model": "Decision Tree",
        "Settings": "max_depth=3, random_state=42",
        "MAE": 0.597222,
        "RMSE": 0.684096,
        "R2": -0.030546
    },
    {
        "Experiment": "EXP-04",
        "Dataset": "cleaned_daily_forecasting.csv",
        "Model": "Random Forest",
        "Settings": "n_estimators=100, max_depth=3",
        "MAE": 0.641453,
        "RMSE": 0.714892,
        "R2": -0.125419
    },
    {
        "Experiment": "EXP-05",
        "Dataset": "cleaned_daily_forecasting.csv",
        "Model": "Gradient Boosting",
        "Settings": "n_estimators=100, learning_rate=0.05, max_depth=2",
        "MAE": 0.710837,
        "RMSE": 0.803982,
        "R2": -0.423395
    }
]

# Create DataFrame
df = pd.DataFrame(experiments)

# Save experiment log
df.to_csv("output/experiment_log.csv", index=False)

print("Experiment log created successfully!")
print(df.to_string(index=False))
print("\nSaved at: output/experiment_log.csv")
