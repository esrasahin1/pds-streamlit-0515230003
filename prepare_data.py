
import pandas as pd
import numpy as np

# Load cleaned dataset
df = pd.read_csv("googleplaystore_cleaned.csv")

# Convert Size to MB
def convert_size(value):
    if pd.isna(value) or value == "Varies with device":
        return np.nan

    if value.endswith("M"):
        return float(value[:-1])

    if value.endswith("k"):
        return float(value[:-1]) / 1024

    return np.nan

df["Size"] = df["Size"].apply(convert_size)

# Convert Price to numeric dollars
df["Price"] = (
    df["Price"]
    .str.replace("$", "", regex=False)
    .astype(float)
)

# Convert Installs to numeric values
df["Installs"] = (
    df["Installs"]
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False)
    .astype(int)
)

# Create target variable
df["Popularity"] = np.where(
    df["Installs"] >= 1_000_000,
    "Popular",
    "Not Popular"
)

print("\n--- PREPARED DATA ---")
print("Rows:", len(df))
print("Size missing values:", df["Size"].isna().sum())
print("Price data type:", df["Price"].dtype)
print("Size data type:", df["Size"].dtype)

print("\n--- TARGET DISTRIBUTION ---")
print(df["Popularity"].value_counts())

# Save prepared data separately
df.to_csv("googleplaystore_prepared.csv", index=False)

print("\nPrepared dataset saved successfully!")
