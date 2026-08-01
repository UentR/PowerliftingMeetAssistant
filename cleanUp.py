import glob
import pandas as pd
from sys import getsizeof

def size(obj):
    return getsizeof(obj)/(1024*1024*1024)

Columns = [
        "Name", "Sex", "Age", "BodyweightKg",
        "Squat1Kg", "Squat2Kg", "Squat3Kg", 
        "Bench1Kg", "Bench2Kg", "Bench3Kg", 
        "Deadlift1Kg", "Deadlift2Kg", "Deadlift3Kg",
        # "Best3SquatKg", "Best3BenchKg", "Best3DeadliftKg",
        "TotalKg", "Goodlift", "Date"
    ]

files = glob.glob('openipf*/openipf*.csv')
df = pd.read_csv(files[0])
print(f"{size(df)}GB, {df.shape=}")

cleaned_df = df.loc[(df["Event"] == "SBD") & (df["Equipment"] == "Raw") & (df["Age"] <= 45), Columns]
print(f"{size(cleaned_df)}GB, {cleaned_df.shape=}")

print("Saving cleaned data to cleaned_data.csv")
cleaned_df.to_csv("data/cleaned_data.csv", index=False)

