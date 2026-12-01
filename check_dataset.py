
import pandas as pd
import os

# Dataset location
DATASET_PATH = "dataset/fake_job_postings.csv"

# Check whether dataset exists
if not os.path.exists(DATASET_PATH):
    print("ERROR: Dataset file not found!")
    exit()

# Load dataset
data = pd.read_csv(DATASET_PATH)

print("\n========== DATASET INFORMATION ==========")

# Total records
print("Total records:", len(data))

# Check target column
if "fraudulent" not in data.columns:
    print("ERROR: fraudulent column not found!")
    exit()

# Count genuine and fake jobs
print("\nClass Distribution:")

counts = data["fraudulent"].value_counts()

print("Genuine Jobs (0):", counts.get(0, 0))
print("Fake Jobs (1):", counts.get(1, 0))

# Calculate percentages
print("\nClass Percentages:")

percentages = data["fraudulent"].value_counts(normalize=True) * 100

print("Genuine Jobs:", round(percentages.get(0, 0), 2), "%")
print("Fake Jobs:", round(percentages.get(1, 0), 2), "%")

# Missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Dataset columns
print("\nDataset Columns:")
print(data.columns.tolist())

print("\n========== INSPECTION COMPLETE ==========")
