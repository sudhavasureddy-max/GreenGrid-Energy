
import pandas as pd
from pathlib import Path

# Dataset folder
DATA_DIR = Path("data")

files = [
    "greengrid_weather_solar.csv",
    "greengrid_daily_summary.csv",
    "greengrid_energy_predictions.csv"
]

for filename in files:
    print("\n" + "=" * 60)
    print(f"DATASET: {filename}")
    print("=" * 60)

    file_path = DATA_DIR / filename
    df = pd.read_csv(file_path)

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nData types:")
    print(df.dtypes)

    print("\nStatistical summary:")
    print(df.describe(include="all"))

