
import sys
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

# ------------------------------------------
# 1. Configure Python import paths
# ------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

from skill_matching.skill_matcher import calculate_skill_match


# ------------------------------------------
# 2. Load datasets
# ------------------------------------------

DATA_DIR = PROJECT_ROOT / "data" / "processed"

val_df = pd.read_csv(DATA_DIR / "validation.csv")
tfidf_df = pd.read_csv(DATA_DIR / "tfidf_matching_results.csv")

print("Validation pairs:", len(val_df))
print("TF-IDF records:", len(tfidf_df))


# ------------------------------------------
# 3. Calculate skill matching scores
# ------------------------------------------

skill_scores = []

for _, row in val_df.iterrows():

    result = calculate_skill_match(
        row["cv_text"],
        row["job_description"]
    )

    skill_scores.append(
        result["match_score"] / 100
    )


# ------------------------------------------
# 4. Merge model results
# ------------------------------------------

results = val_df[
    ["candidate_id", "job_id", "relevance_label"]
].copy()

results["skill_score"] = skill_scores

results = results.merge(
    tfidf_df[
        ["candidate_id", "job_id", "tfidf_score"]
    ],
    on=["candidate_id", "job_id"],
    how="left",
    validate="one_to_one"
)

if results["tfidf_score"].isna().any():
    raise ValueError("Missing TF-IDF scores.")

y_true = results["relevance_label"].to_numpy()


# ------------------------------------------
# 5. Evaluation function
# ------------------------------------------

def evaluate_model(name, scores):

    scores = pd.Series(scores).to_numpy()

    auc = roc_auc_score(y_true, scores)

    avg_precision = average_precision_score(
        y_true, scores
    )

    precision, recall, thresholds = precision_recall_curve(
        y_true, scores
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = f1_values.argmax()
    best_threshold = thresholds[best_index]

    predictions = (
        scores >= best_threshold
    ).astype(int)

    p = precision_score(
        y_true, predictions, zero_division=0
    )

    r = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    print(f"\n{name}")
    print("-" * 45)
    print("ROC-AUC:", round(auc, 4))
    print("Average Precision:", round(avg_precision, 4))
    print("Best threshold:", round(best_threshold, 4))
    print("Precision:", round(p, 4))
    print("Recall:", round(r, 4))
    print("F1-score:", round(f1, 4))

    return {
        "model": name,
        "roc_auc": auc,
        "average_precision": avg_precision,
        "threshold": best_threshold,
        "precision": p,
        "recall": r,
        "f1": f1
    }


# ------------------------------------------
# 6. Compare models
# ------------------------------------------

print("\n" + "=" * 55)
print("VALIDATION MODEL COMPARISON")
print("=" * 55)

skill_metrics = evaluate_model(
    "Rule-Based Skill Matching",
    results["skill_score"]
)

tfidf_metrics = evaluate_model(
    "TF-IDF Matching",
    results["tfidf_score"]
)


# ------------------------------------------
# 7. Save comparison results
# ------------------------------------------

comparison = pd.DataFrame([
    skill_metrics,
    tfidf_metrics
])

comparison = comparison.sort_values(
    by="roc_auc",
    ascending=False
)

comparison.to_csv(
    DATA_DIR / "validation_model_comparison.csv",
    index=False
)

results.to_csv(
    DATA_DIR / "validation_combined_results.csv",
    index=False
)


# ------------------------------------------
# 8. Display final report
# ------------------------------------------

print("\nFINAL MODEL COMPARISON")
print("=" * 55)

print(comparison.round(4).to_string(index=False))

print("\nBest model:", comparison.iloc[0]["model"])

print("\nSaved files:")
print("1. validation_model_comparison.csv")
print("2. validation_combined_results.csv")

print("\nMODEL COMPARISON COMPLETED")
