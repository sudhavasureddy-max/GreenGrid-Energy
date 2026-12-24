import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

file_path = BASE_DIR / "data" / "greengrid_daily_summary.csv"

df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Dates:", df["date"].duplicated().sum())

df["previous_day_solar_kwh"] = df["total_solar_kwh"].shift(1)
df["next_day_solar_kwh"] = df["total_solar_kwh"].shift(-1)

df = df.dropna(
    subset=["previous_day_solar_kwh", "next_day_solar_kwh"]
)

cleaned_df = df[
    [
        "date",
        "avg_temp_c",
        "peak_irradiance_wm2",
        "cloud_cover_avg_pct",
        "wind_avg_kmh",
        "previous_day_solar_kwh",
        "next_day_solar_kwh"
    ]
]

output_dir = BASE_DIR / "output"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "cleaned_daily_forecasting.csv"

cleaned_df.to_csv(output_path, index=False)

print("\nCleaned Dataset Shape:", cleaned_df.shape)
print("\nFirst 5 Rows:")
print(cleaned_df.head())

print("\nCleaned dataset saved successfully!")
print("Saved at:", output_path)