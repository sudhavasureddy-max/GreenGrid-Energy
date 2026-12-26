

import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "weather_experiment_log.csv"
results_path = output_dir / "weather_model_results.csv"

if not results_path.exists():
    raise FileNotFoundError("weather_model_results.csv not found.")

results = pd.read_csv(results_path)

required_columns = ["Model", "Validation_MAE", "Validation_RMSE", "Validation_R2"]

if not all(column in results.columns for column in required_columns):
    raise ValueError("The model results file has unexpected columns.")

experiments = []

for index, row in results.iterrows():
    experiments.append({
        "Experiment": f"EXP-V2-{index + 1:02d}",
        "Dataset": "weather_daily_forecasting.csv",
        "Model": row["Model"],
        "Settings": "Same-date target, 4 weather features, chronological train-validation-test split",
        "Validation_MAE": row["Validation_MAE"],
        "Validation_RMSE": row["Validation_RMSE"],
        "Validation_R2": row["Validation_R2"]
    })

new_df = pd.DataFrame(experiments)

if output_path.exists():
    old_df = pd.read_csv(output_path)
    df = pd.concat([old_df, new_df], ignore_index=True)
    df = df.drop_duplicates(subset=["Experiment"], keep="last")
else:
    df = new_df

df.to_csv(output_path, index=False)

print("Weather experiment log updated successfully!")
print(df.to_string(index=False))
print("\nSaved at:", output_path)
