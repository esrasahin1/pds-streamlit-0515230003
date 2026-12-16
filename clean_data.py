
import pandas as pd

# Load original dataset
df = pd.read_csv("googleplaystore.csv")

print("Original number of rows:", len(df))

# Remove duplicate rows
df = df.drop_duplicates()

# Remove the malformed row with an invalid rating
df = df[df["Rating"].isna() | (df["Rating"] <= 5)]

print("Rows after cleaning:", len(df))
print("Remaining duplicates:", df.duplicated().sum())
print("Ratings above 5:", (df["Rating"] > 5).sum())

# Save cleaned dataset as a new file
df.to_csv("googleplaystore_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
