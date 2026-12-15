
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data/processed")

# Load training and validation datasets
train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

# Replace any missing text with empty strings
train_cv = train_df["cv_text"].fillna("")
train_jobs = train_df["job_description"].fillna("")

val_cv = val_df["cv_text"].fillna("")
val_jobs = val_df["job_description"].fillna("")

# Fit vocabulary using training data only
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000
)

vectorizer.fit(
    pd.concat([train_cv, train_jobs], ignore_index=True)
)

# Transform validation CVs and job descriptions
cv_vectors = vectorizer.transform(val_cv)
job_vectors = vectorizer.transform(val_jobs)

# Calculate cosine similarity for each pair
similarities = []

for i in range(len(val_df)):
    score = cosine_similarity(
        cv_vectors[i],
        job_vectors[i]
    )[0][0]

    similarities.append(round(float(score), 4))

# Create results
results = val_df[[
    "candidate_id",
    "job_id",
    "relevance_label"
]].copy()

results["tfidf_score"] = similarities

# Save results
output_file = DATA_DIR / "tfidf_matching_results.csv"
results.to_csv(output_file, index=False)

print("=" * 50)
print("TF-IDF MATCHING COMPLETED")
print("=" * 50)

print("\nTotal pairs:", len(results))
print("Vocabulary size:", len(vectorizer.vocabulary_))

print(
    "\nAverage TF-IDF score by relevance label:"
)

print(
    results.groupby("relevance_label")["tfidf_score"]
    .mean()
    .round(4)
)

print("\nSample results:")
print(results.head(10).to_string(index=False))

print("\nSaved to:", output_file)
