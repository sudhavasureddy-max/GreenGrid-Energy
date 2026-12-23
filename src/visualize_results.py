import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

file_path = BASE_DIR / "output" / "baseline_predictions.csv"

df = pd.read_csv(file_path)

plt.figure(figsize=(10, 5))

plt.plot(df["Actual Solar Output"].values, marker="o", label="Actual Output")
plt.plot(df["Predicted Solar Output"].values, marker="o", label="Predicted Output")

plt.title("Actual vs Predicted Solar Energy Output")
plt.xlabel("Test Sample")
plt.ylabel("Solar Energy (kWh)")
plt.legend()
plt.grid(True)

output_path = BASE_DIR / "output" / "baseline_comparison.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("Visualization saved successfully!")
print("Saved at:", output_path)