
import pandas as pd

# Load the energy predictions dataset
df = pd.read_csv("data/greengrid_energy_predictions.csv")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Description:")
print(df.describe())

# Additional dataset checks

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nUnique Sites:")
print(df["site_id"].nunique())

print("\nRecords per Site:")
print(df["site_id"].value_counts())

# Convert timestamp into datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

print("\nDate Range:")
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())

print("\nTarget Statistics:")
print(df["solar_generation_kwh"].describe())

print("\nRows with Anomaly Flag:")
print(df["anomaly_flag"].value_counts())
