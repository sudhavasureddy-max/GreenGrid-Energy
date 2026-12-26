
import json
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

base_dir = Path(__file__).resolve().parents[1]

output_dir = base_dir / "output"
output_dir.mkdir(parents=True, exist_ok=True)

log_path = output_dir / "weather_experiment_log.csv"
metadata_path = output_dir / "models" / "weather_model_v3_metadata.json"
evaluation_path = output_dir / "weather_test_evaluation.json"
results_path = output_dir / "weather_model_results.csv"

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

with open(evaluation_path, "r", encoding="utf-8") as file:
    evaluation = json.load(file)

validation_rmse = None
validation_r2 = None

if results_path.exists():
    results = pd.read_csv(results_path)
    selected = results[
        results["Model"].str.strip() == metadata["model_name"]
    ]

    if not selected.empty:
        validation_rmse = float(selected.iloc[0]["Validation_RMSE"])
        validation_r2 = float(selected.iloc[0]["Validation_R2"])

experiment = {
    "Experiment": "EXP-V3-01",
    "Model_Version": metadata["model_version"],
    "Dataset": "weather_daily_forecasting.csv",
    "Dataset_Records": 90,
    "Model": metadata["model_name"],
    "Settings": "Same-day solar target, 4 weather features, chronological 60/20/20 train-validation-test split",
    "Training_Records": metadata["training_records"],
    "Validation_Records": metadata["validation_records"],
    "Test_Records": evaluation["test_records"],
    "Validation_MAE": metadata["validation_mae"],
    "Validation_RMSE": validation_rmse,
    "Validation_R2": validation_r2,
    "Test_MAE": evaluation["test_mae"],
    "Test_RMSE": evaluation["test_rmse"],
    "Test_R2": evaluation["test_r2"],
    "Acceptance_Target_MAE_kWh": evaluation["acceptance_target_mae_kwh"],
    "Acceptance_Passed": evaluation["test_mae_below_target"],
    "Recorded_At_UTC": datetime.now(timezone.utc).isoformat()
}

new_row = pd.DataFrame([experiment])

if log_path.exists():
    old_log = pd.read_csv(log_path)

    old_log = old_log[
        old_log["Experiment"] != "EXP-V3-01"
    ]

    final_log = pd.concat(
        [old_log, new_row],
        ignore_index=True
    )
else:
    final_log = new_row

final_log.to_csv(log_path, index=False)

print("V3 experiment logged successfully!")
print(new_row.to_string(index=False))
print("\nComplete experiment log saved to:", log_path)
