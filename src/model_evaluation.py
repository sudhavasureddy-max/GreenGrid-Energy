import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[1]

file_path = BASE_DIR / "output" / "baseline_predictions.csv"

df = pd.read_csv(file_path)

actual = df["Actual Solar Output"]
predicted = df["Predicted Solar Output"]

mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = mse ** 0.5
r2 = r2_score(actual, predicted)

print("MODEL EVALUATION RESULTS")
print("------------------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

if mae <= 0.5:
    print("Target achieved!")
else:
    print("Target not achieved. Model improvement required.")