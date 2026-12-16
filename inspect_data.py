
import pandas as pd

df = pd.read_csv("googleplaystore_cleaned.csv")

# Convert install values such as "1,000+" into numbers
df["Installs"] = (
    df["Installs"]
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False)
    .astype(int)
)

# Create the target variable
df["Popularity"] = df["Installs"].apply(
    lambda x: "Popular" if x >= 1_000_000 else "Not Popular"
)

print("\n--- TARGET DISTRIBUTION ---")
print(df["Popularity"].value_counts())

print("\n--- TARGET PERCENTAGES ---")
print((df["Popularity"].value_counts(normalize=True) * 100).round(2))

print("\n--- INSTALLS SUMMARY ---")
print(df["Installs"].describe())
