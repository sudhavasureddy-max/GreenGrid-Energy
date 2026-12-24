
import pandas as pd

df = pd.read_csv("data/greengrid_energy_predictions.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    by=["timestamp", "site_id"]
).reset_index(drop=True)

df = df.drop_duplicates(
    subset=["site_id", "timestamp"],
    keep="first"
).reset_index(drop=True)

df["hour"] = df["timestamp"].dt.hour
df["month"] = df["timestamp"].dt.month
df["day_of_week"] = df["timestamp"].dt.day_of_week

df.to_csv(
    "output/cleaned_energy_predictions.csv",
    index=False
)

print("Dataset preparation completed!")
print("Final shape:", df.shape)
print("\nNew time features:")
print(df[["timestamp", "hour", "month", "day_of_week"]].head())
print("\nSaved successfully!")
