
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]

data_path = base_dir / "output" / "weather_test_predictions.csv"
output_path = base_dir / "output" / "weather_residual_plot.png"

df = pd.read_csv(data_path)

plt.figure(figsize=(9, 5))

plt.scatter(
    df["predicted_solar_kwh"],
    df["residual_kwh"],
    alpha=0.8
)

plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Solar Generation (kWh)")
plt.ylabel("Residual Error (kWh)")
plt.title("Next-Day Solar Forecasting - Residual Analysis")

plt.grid(True)
plt.tight_layout()

plt.savefig(output_path, dpi=300)
plt.close()

print("Residual analysis completed successfully!")
print("Test MAE:", round(df["residual_kwh"].abs().mean(), 4))
print("Mean residual:", round(df["residual_kwh"].mean(), 4))
print("Plot saved to:", output_path)
