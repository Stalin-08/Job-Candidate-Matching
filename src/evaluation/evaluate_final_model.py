
import sys
import json
import pandas as pd

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ------------------------------------------
# 1. Configure project paths
# ------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

sys.path.insert(0, str(SRC_DIR))

from skill_matching.skill_matcher import calculate_skill_match


# ------------------------------------------
# 2. Load datasets and frozen configuration
# ------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

config_file = DATA_DIR / "hybrid_model_config.json"

with open(config_file, "r", encoding="utf-8") as file:
    config = json.load(file)

skill_weight = config["skill_weight"]
tfidf_weight = config["tfidf_weight"]
threshold = config["decision_threshold"]

print("=" * 60)
print("FINAL HYBRID MODEL EVALUATION")
print("=" * 60)

print("Training pairs:", len(train_df))
print("Test pairs:", len(test_df))

print("\nFrozen model configuration:")
print("Skill weight:", skill_weight)
print("TF-IDF weight:", tfidf_weight)
print("Decision threshold:", threshold)


# ------------------------------------------
# 3. Fit TF-IDF using training data only
# ------------------------------------------

train_text = pd.concat(
    [
        train_df["cv_text"].fillna(""),
        train_df["job_description"].fillna("")
    ],
    ignore_index=True
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000
)

vectorizer.fit(train_text)

# Transform unseen test data
test_cv_vectors = vectorizer.transform(
    test_df["cv_text"].fillna("")
)

test_job_vectors = vectorizer.transform(
    test_df["job_description"].fillna("")
)

print("\nTF-IDF vocabulary size:", len(vectorizer.vocabulary_))


# ------------------------------------------
# 4. Calculate TF-IDF scores
# ------------------------------------------

tfidf_scores = []

for i in range(len(test_df)):

    score = cosine_similarity(
        test_cv_vectors[i],
        test_job_vectors[i]
    )[0][0]

    tfidf_scores.append(float(score))


# ------------------------------------------
# 5. Calculate skill matching scores
# ------------------------------------------

skill_scores = []
matched_skills_list = []
missing_skills_list = []

for _, row in test_df.iterrows():

    match = calculate_skill_match(
        row["cv_text"],
        row["job_description"]
    )

    skill_scores.append(
        match["match_score"] / 100
    )

    matched_skills_list.append(
        ", ".join(match["matched_skills"])
    )

    missing_skills_list.append(
        ", ".join(match["missing_skills"])
    )


# ------------------------------------------
# 6. Calculate frozen hybrid scores
# ------------------------------------------

results = test_df[
    [
        "candidate_id",
        "job_id",
        "candidate_family",
        "job_family",
        "relevance_label"
    ]
].copy()

results["skill_score"] = skill_scores
results["tfidf_score"] = tfidf_scores

results["hybrid_score"] = (
    skill_weight * results["skill_score"]
    + tfidf_weight * results["tfidf_score"]
)

results["matched_skills"] = matched_skills_list
results["missing_skills"] = missing_skills_list

# Apply threshold selected on validation data
results["predicted_label"] = (
    results["hybrid_score"] >= threshold
).astype(int)


# ------------------------------------------
# 7. Evaluate on unseen test labels
# ------------------------------------------

y_true = results["relevance_label"]
y_pred = results["predicted_label"]
y_scores = results["hybrid_score"]

metrics = {
    "roc_auc": roc_auc_score(y_true, y_scores),
    "average_precision": average_precision_score(
        y_true, y_scores
    ),
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(
        y_true, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_true, y_pred, zero_division=0
    ),
    "f1_score": f1_score(
        y_true, y_pred, zero_division=0
    )
}


# ------------------------------------------
# 8. Generate final candidate rankings
# ------------------------------------------

rankings = results.sort_values(
    by=["job_id", "hybrid_score"],
    ascending=[True, False]
).copy()

rankings["rank"] = (
    rankings.groupby("job_id").cumcount() + 1
)

rankings.to_csv(
    DATA_DIR / "final_candidate_rankings.csv",
    index=False
)


# ------------------------------------------
# 9. Save evaluation results
# ------------------------------------------

results.to_csv(
    DATA_DIR / "final_test_results.csv",
    index=False
)

with open(
    DATA_DIR / "final_test_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        {
            "model": "Hybrid Skill Matching + TF-IDF",
            "configuration": config,
            "test_metrics": {
                key: round(float(value), 4)
                for key, value in metrics.items()
            }
        },
        file,
        indent=4
    )


# ------------------------------------------
# 10. Display final report
# ------------------------------------------

print("\n" + "=" * 60)
print("FINAL TEST METRICS")
print("=" * 60)

for metric, value in metrics.items():
    print(f"{metric.upper()}: {value:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        zero_division=0
    )
)

print("\nSample candidate rankings:")

print(
    rankings[
        [
            "job_id",
            "candidate_id",
            "hybrid_score",
            "rank",
            "matched_skills"
        ]
    ].groupby("job_id").head(3).to_string(index=False)
)

print("\nSaved files:")
print("- final_test_results.csv")
print("- final_test_metrics.json")
print("- final_candidate_rankings.csv")

print("\nFINAL EVALUATION COMPLETED")
