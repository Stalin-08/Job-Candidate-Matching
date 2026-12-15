
import sys
import json
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

# ------------------------------------------
# 1. Configure project paths and imports
# ------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

sys.path.insert(0, str(SRC_DIR))

from skill_matching.skill_matcher import calculate_skill_match


# ------------------------------------------
# 2. Load validation datasets
# ------------------------------------------

val_df = pd.read_csv(DATA_DIR / "validation.csv")
tfidf_df = pd.read_csv(DATA_DIR / "tfidf_matching_results.csv")

print("Validation pairs:", len(val_df))
print("TF-IDF records:", len(tfidf_df))

results = val_df[
    [
        "candidate_id",
        "job_id",
        "relevance_label",
        "cv_text",
        "job_description"
    ]
].copy()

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


# ------------------------------------------
# 3. Calculate skill matching scores
# ------------------------------------------

skill_scores = []

for _, row in results.iterrows():

    match = calculate_skill_match(
        row["cv_text"],
        row["job_description"]
    )

    skill_scores.append(
        match["match_score"] / 100
    )

results["skill_score"] = skill_scores

y_true = results["relevance_label"].to_numpy()


# ------------------------------------------
# 4. Experiment with different weights
# ------------------------------------------

weight_results = []

for skill_weight in [
    0.0, 0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8, 0.9, 1.0
]:

    tfidf_weight = 1.0 - skill_weight

    hybrid_score = (
        skill_weight * results["skill_score"]
        + tfidf_weight * results["tfidf_score"]
    )

    auc = roc_auc_score(y_true, hybrid_score)

    avg_precision = average_precision_score(
        y_true, hybrid_score
    )

    weight_results.append({
        "skill_weight": skill_weight,
        "tfidf_weight": tfidf_weight,
        "roc_auc": auc,
        "average_precision": avg_precision
    })


weight_df = pd.DataFrame(weight_results)

best_row = weight_df.sort_values(
    by=["average_precision", "roc_auc"],
    ascending=False
).iloc[0]

best_skill_weight = float(best_row["skill_weight"])
best_tfidf_weight = float(best_row["tfidf_weight"])


# ------------------------------------------
# 5. Calculate hybrid scores
# ------------------------------------------

results["hybrid_score"] = (
    best_skill_weight * results["skill_score"]
    + best_tfidf_weight * results["tfidf_score"]
)


# ------------------------------------------
# 6. Select validation threshold
# ------------------------------------------

precision, recall, thresholds = precision_recall_curve(
    y_true,
    results["hybrid_score"]
)

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = f1_values.argmax()

best_threshold = float(thresholds[best_index])

predictions = (
    results["hybrid_score"] >= best_threshold
).astype(int)


# ------------------------------------------
# 7. Evaluate hybrid model
# ------------------------------------------

auc = roc_auc_score(
    y_true,
    results["hybrid_score"]
)

avg_precision = average_precision_score(
    y_true,
    results["hybrid_score"]
)

precision_value = precision_score(
    y_true,
    predictions,
    zero_division=0
)

recall_value = recall_score(
    y_true,
    predictions,
    zero_division=0
)

f1_value = f1_score(
    y_true,
    predictions,
    zero_division=0
)


# ------------------------------------------
# 8. Save results
# ------------------------------------------

results["predicted_label"] = predictions

results.to_csv(
    DATA_DIR / "hybrid_matching_results.csv",
    index=False
)

weight_df.to_csv(
    DATA_DIR / "hybrid_weight_experiment.csv",
    index=False
)

config = {
    "skill_weight": best_skill_weight,
    "tfidf_weight": best_tfidf_weight,
    "decision_threshold": best_threshold,
    "selection_metric": "validation average precision"
}

with open(
    DATA_DIR / "hybrid_model_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(config, file, indent=4)


# ------------------------------------------
# 9. Display results
# ------------------------------------------

print("\n" + "=" * 55)
print("HYBRID MATCHING ENGINE")
print("=" * 55)

print("\nSelected weights:")
print("Skill weight:", best_skill_weight)
print("TF-IDF weight:", best_tfidf_weight)

print("\nBest validation threshold:", round(best_threshold, 4))

print("\nEvaluation results:")
print("ROC-AUC:", round(auc, 4))
print("Average Precision:", round(avg_precision, 4))
print("Precision:", round(precision_value, 4))
print("Recall:", round(recall_value, 4))
print("F1-score:", round(f1_value, 4))

print("\nWeight experiment:")
print(weight_df.round(4).to_string(index=False))

print("\nSample matching results:")
print(
    results[
        [
            "candidate_id",
            "job_id",
            "skill_score",
            "tfidf_score",
            "hybrid_score",
            "predicted_label"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved files:")
print("- hybrid_matching_results.csv")
print("- hybrid_weight_experiment.csv")
print("- hybrid_model_config.json")

print("\nHYBRID MATCHING COMPLETED")
