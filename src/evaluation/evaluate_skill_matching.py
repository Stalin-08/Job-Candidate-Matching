
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

INPUT_FILE = Path("data/processed/skill_matching_results.csv")

df = pd.read_csv(INPUT_FILE)

# Actual weak labels
y_true = df["relevance_label"]

# Skill matching scores
y_scores = df["match_score"] / 100

# Threshold for binary prediction
threshold = 0.50
y_pred = (y_scores >= threshold).astype(int)

print("=" * 50)
print("SKILL MATCHING EVALUATION")
print("=" * 50)

print("\nAverage score by relevance label:")
print(
    df.groupby("relevance_label")["match_score"]
    .mean()
    .round(2)
)

print("\nROC-AUC:", round(roc_auc_score(y_true, y_scores), 4))

print("\nPrecision:", round(precision_score(y_true, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 4))
print("F1-score:", round(f1_score(y_true, y_pred, zero_division=0), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, zero_division=0))

print("\nEvaluation completed.")
