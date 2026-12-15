
import pandas as pd
import re
import json

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "synthetic" / "candidate_feedback.csv"
OUTPUT_DIR = ROOT / "data" / "processed" / "c7"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

print("=" * 65)
print("C7 - SENTIMENT DATA PREPARATION")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

# Basic validation
required_columns = [
    "feedback_id",
    "feedback_text",
    "sentiment",
    "sentiment_label"
]

assert all(col in df.columns for col in required_columns)
assert len(df) == 400
assert df["feedback_text"].nunique() == len(df)
assert df["feedback_text"].notna().all()

# Clean text without removing negation words
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["feedback_text"].apply(clean_text)

# Verify label mapping
label_mapping = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

assert all(
    label_mapping[row.sentiment] == row.sentiment_label
    for row in df.itertuples()
)

# Split 70/15/15 with stratification
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["sentiment_label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["sentiment_label"]
)

# Ensure no duplicate text crosses splits
assert set(train_df.clean_text).isdisjoint(set(val_df.clean_text))
assert set(train_df.clean_text).isdisjoint(set(test_df.clean_text))
assert set(val_df.clean_text).isdisjoint(set(test_df.clean_text))

train_df.to_csv(OUTPUT_DIR / "feedback_train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "feedback_validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "feedback_test.csv", index=False)

# Vocabulary statistics
vectorizer = CountVectorizer()
vectorizer.fit(train_df["clean_text"])

stats = {
    "total_records": len(df),
    "unique_feedback": int(df.clean_text.nunique()),
    "duplicate_feedback": int(df.clean_text.duplicated().sum()),
    "vocabulary_size": len(vectorizer.vocabulary_),
    "random_seed": SEED,
    "split_strategy": "Stratified 70/15/15",
    "train_records": len(train_df),
    "validation_records": len(val_df),
    "test_records": len(test_df),
    "class_distribution": {
        str(k): int(v)
        for k, v in df.sentiment.value_counts().items()
    },
    "average_words": float(
        df.clean_text.str.split().str.len().mean()
    )
}

with open(OUTPUT_DIR / "dataset_statistics.json", "w") as f:
    json.dump(stats, f, indent=4)

print("\nDataset statistics:")
print(json.dumps(stats, indent=4))

print("\nSplit distributions:")

for name, split in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    print(f"\n{name}: {len(split)} records")
    print(split.sentiment.value_counts())

print("\nC7 DATA PREPARATION COMPLETED")
