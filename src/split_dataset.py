
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

INPUT_FILE = Path("data/processed/candidate_job_pairs.csv")
OUTPUT_DIR = Path("data/processed")

df = pd.read_csv(INPUT_FILE)

# Get unique candidate IDs
candidate_ids = df["candidate_id"].unique()

# First split: 70% train, 30% temporary
train_ids, temp_ids = train_test_split(
    candidate_ids,
    test_size=0.30,
    random_state=42
)

# Second split: 15% validation, 15% test
val_ids, test_ids = train_test_split(
    temp_ids,
    test_size=0.50,
    random_state=42
)

# Split pairs using candidate IDs
train_df = df[df["candidate_id"].isin(train_ids)].copy()
val_df = df[df["candidate_id"].isin(val_ids)].copy()
test_df = df[df["candidate_id"].isin(test_ids)].copy()

# Save datasets
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Report
print("DATASET SPLITTING COMPLETED")
print("-" * 45)

for name, data in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name} dataset")
    print("Pairs:", len(data))
    print("Unique candidates:", data["candidate_id"].nunique())
    print("Label distribution:")
    print(data["relevance_label"].value_counts())

# Check candidate overlap
train_set = set(train_ids)
val_set = set(val_ids)
test_set = set(test_ids)

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

print("\nCandidate overlap check: PASSED")
print("No candidate appears in multiple splits.")
