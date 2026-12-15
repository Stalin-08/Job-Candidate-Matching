
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/synthetic")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
cvs = pd.read_csv(DATA_DIR / "cvs.csv")
jobs = pd.read_csv(DATA_DIR / "job_descriptions.csv")

# Create every possible candidate-job combination
pairs = cvs.merge(jobs, how="cross")

# Generate weak relevance labels
pairs["relevance_label"] = (
    pairs["job_family_x"] == pairs["job_family_y"]
).astype(int)

# Rename columns for clarity
pairs = pairs.rename(columns={
    "job_family_x": "candidate_family",
    "job_family_y": "job_family"
})

# Select required columns
matching_data = pairs[[
    "candidate_id",
    "job_id",
    "candidate_family",
    "job_family",
    "cv_text",
    "job_description",
    "relevance_label"
]]

# Save dataset
output_file = OUTPUT_DIR / "candidate_job_pairs.csv"
matching_data.to_csv(output_file, index=False)

# Report
print("CANDIDATE-JOB DATASET CREATED")
print("-" * 45)

print("Total pairs:", len(matching_data))
print("\nRelevance distribution:")
print(matching_data["relevance_label"].value_counts())

print("\nRelevance percentage:")
print(
    matching_data["relevance_label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nSample records:")
print(matching_data.head())

print("\nSaved to:", output_file)
