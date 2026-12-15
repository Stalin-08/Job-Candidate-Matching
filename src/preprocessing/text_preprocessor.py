
import re
import sys
import json
import pandas as pd

from pathlib import Path
from collections import Counter
from nltk.stem import WordNetLemmatizer
import nltk


# ------------------------------------------
# 1. Project configuration
# ------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


# ------------------------------------------
# 2. Download required lemmatization data
# ------------------------------------------

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")

try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()


# ------------------------------------------
# 3. Text normalization and tokenization
# ------------------------------------------

def normalize_text(text):
    """Lowercase and normalize whitespace."""

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_text(text):
    """Tokenize text while preserving common technical terms."""

    pattern = (
        r"c\+\+|c#|\.net|node\.js|"
        r"[a-z0-9]+(?:[._+#/-][a-z0-9]+)*"
    )

    return re.findall(pattern, text)


def preprocess_text(text):
    """Normalize, tokenize, and lemmatize text."""

    normalized = normalize_text(text)

    tokens = tokenize_text(normalized)

    # Keep useful technical terms and remove common stopwords
    stopwords = {
        "the", "a", "an", "and", "or", "is", "are",
        "was", "were", "to", "of", "in", "on", "for",
        "with", "by", "at", "from", "as", "this",
        "that", "it", "be", "been", "being"
    }

    tokens = [
        token for token in tokens
        if token not in stopwords
    ]

    lemmas = [
        lemmatizer.lemmatize(token)
        for token in tokens
    ]

    return " ".join(lemmas)


# ------------------------------------------
# 4. Load original datasets
# ------------------------------------------

cvs = pd.read_csv(DATA_DIR / "cvs.csv")
jobs = pd.read_csv(DATA_DIR / "job_descriptions.csv")


# ------------------------------------------
# 5. Process CV data
# ------------------------------------------

# Preserve structured fields separately
cvs_processed = cvs.copy()

cvs_processed["skills_structured"] = cvs["skills"]
cvs_processed["education_structured"] = cvs["education"]
cvs_processed["experience_years_structured"] = (
    cvs["experience_years"]
)

# Process free-text fields
cvs_processed["cv_text_clean"] = (
    cvs["cv_text"].apply(preprocess_text)
)

cvs_processed["experience_description_clean"] = (
    cvs["experience_description"].apply(preprocess_text)
)


# ------------------------------------------
# 6. Process job descriptions
# ------------------------------------------

jobs_processed = jobs.copy()

jobs_processed["job_description_clean"] = (
    jobs["job_description"].apply(preprocess_text)
)


# ------------------------------------------
# 7. Vocabulary statistics
# ------------------------------------------

all_text = (
    cvs_processed["cv_text_clean"].tolist()
    + jobs_processed["job_description_clean"].tolist()
)

all_tokens = []

for text in all_text:
    all_tokens.extend(text.split())

vocabulary = sorted(set(all_tokens))

token_counts = Counter(all_tokens)


# ------------------------------------------
# 8. Save processed datasets
# ------------------------------------------

cvs_processed.to_csv(
    OUTPUT_DIR / "cvs_preprocessed.csv",
    index=False
)

jobs_processed.to_csv(
    OUTPUT_DIR / "job_descriptions_preprocessed.csv",
    index=False
)


# ------------------------------------------
# 9. Generate corpus statistics
# ------------------------------------------

stats = {
    "random_seed": RANDOM_SEED,
    "total_cvs": len(cvs_processed),
    "total_job_descriptions": len(jobs_processed),
    "total_documents": len(all_text),
    "total_tokens": len(all_tokens),
    "vocabulary_size": len(vocabulary),
    "average_tokens_per_document": (
        round(len(all_tokens) / len(all_text), 2)
        if all_text else 0
    ),
    "top_20_terms": dict(token_counts.most_common(20)),
    "cv_family_distribution": (
        cvs_processed["job_family"]
        .value_counts()
        .to_dict()
    ),
    "split_strategy": (
        "70% train, 15% validation, 15% test; "
        "split by candidate ID"
    )
}

with open(
    OUTPUT_DIR / "corpus_statistics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(stats, file, indent=4)


# ------------------------------------------
# 10. Display results
# ------------------------------------------

print("=" * 55)
print("TEXT PREPROCESSING COMPLETED")
print("=" * 55)

print("\nCV records:", len(cvs_processed))
print("Job descriptions:", len(jobs_processed))

print("\nTotal tokens:", len(all_tokens))
print("Vocabulary size:", len(vocabulary))

print(
    "Average tokens per document:",
    stats["average_tokens_per_document"]
)

print("\nTop 20 terms:")

for term, count in token_counts.most_common(20):
    print(f"{term}: {count}")

print("\nSample original CV:")
print(cvs["cv_text"].iloc[0])

print("\nSample processed CV:")
print(cvs_processed["cv_text_clean"].iloc[0])

print("\nSaved files:")
print("- cvs_preprocessed.csv")
print("- job_descriptions_preprocessed.csv")
print("- corpus_statistics.json")

print("\nC1 TEXT PREPROCESSING COMPLETED")
