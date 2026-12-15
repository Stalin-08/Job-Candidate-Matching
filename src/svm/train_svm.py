
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "c5"

sys.path.insert(0, str(SRC_DIR))

from skill_matching.skill_matcher import calculate_skill_match
from svm.linear_svm import LinearSVM

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

# ---------------------------------------------------------
# 1. LOAD TRAINING AND VALIDATION DATA
# ---------------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

print("=" * 65)
print("C5 - LINEAR SVM FROM SCRATCH")
print("=" * 65)

print("Training records:", len(train_df))
print("Validation records:", len(val_df))

# Verify candidate-level separation.
assert set(train_df["candidate_id"]).isdisjoint(
    set(val_df["candidate_id"])
)

print("Candidate split verification: PASSED")

# ---------------------------------------------------------
# 2. PREPARE TEXT CORPUS
# ---------------------------------------------------------

train_cv_texts = (
    train_df["cv_text"].fillna("").astype(str).tolist()
)

train_jd_texts = (
    train_df["job_description"].fillna("").astype(str).tolist()
)

# Fit TF-IDF using training data only.
tfidf_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

tfidf_vectorizer.fit(
    train_cv_texts + train_jd_texts
)

print("TF-IDF vocabulary:", len(tfidf_vectorizer.vocabulary_))

# ---------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------

def create_features(df, fit_scaler=False, scaler=None):

    cv_matrix = tfidf_vectorizer.transform(
        df["cv_text"].fillna("").astype(str)
    )

    jd_matrix = tfidf_vectorizer.transform(
        df["job_description"].fillna("").astype(str)
    )

    # Element-wise absolute difference between CV and JD.
    difference = abs(cv_matrix - jd_matrix)

    # Element-wise product captures shared lexical features.
    similarity_features = cv_matrix.multiply(jd_matrix)

    # Skill matching feature.
    skill_scores = []

    for _, row in df.iterrows():

        result = calculate_skill_match(
            str(row["cv_text"]),
            str(row["job_description"])
        )

        skill_scores.append(
            result["match_score"] / 100.0
        )

    skill_scores = np.array(skill_scores).reshape(-1, 1)

    # Text similarity as an engineered numeric feature.
    text_similarity = np.asarray(
        similarity_features.sum(axis=1)
    ).reshape(-1, 1)

    # Difference magnitude as another numeric feature.
    text_difference = np.asarray(
        difference.sum(axis=1)
    ).reshape(-1, 1)

    # Combine structured numerical features.
    numeric_features = np.hstack([
        skill_scores,
        text_similarity,
        text_difference
    ])

    if fit_scaler:
        scaler = StandardScaler()
        numeric_features = scaler.fit_transform(
            numeric_features
        )
    else:
        numeric_features = scaler.transform(
            numeric_features
        )

    # Combine sparse text features and numeric features.
    from scipy.sparse import hstack, csr_matrix

    combined_features = hstack([
        cv_matrix,
        jd_matrix,
        similarity_features,
        difference,
        csr_matrix(numeric_features)
    ]).tocsr()

    return combined_features, scaler


# ---------------------------------------------------------
# 4. CREATE TRAINING AND VALIDATION FEATURES
# ---------------------------------------------------------

print("\nCreating training features...")

X_train, scaler = create_features(
    train_df,
    fit_scaler=True
)

print("Creating validation features...")

X_val, _ = create_features(
    val_df,
    fit_scaler=False,
    scaler=scaler
)

# Convert sparse matrices to dense arrays for custom NumPy SVM.
# This is manageable for the current dataset and vocabulary.
X_train = X_train.toarray()
X_val = X_val.toarray()

# ---------------------------------------------------------
# 5. CONVERT LABELS TO -1 AND +1
# ---------------------------------------------------------

y_train = np.where(
    train_df["relevance_label"].to_numpy() == 1,
    1,
    -1
)

y_val = np.where(
    val_df["relevance_label"].to_numpy() == 1,
    1,
    -1
)

print("\nTraining label distribution:")
print(pd.Series(y_train).value_counts())

# ---------------------------------------------------------
# 6. TRAIN CUSTOM LINEAR SVM
# ---------------------------------------------------------

svm = LinearSVM(
    learning_rate=0.01,
    lambda_param=0.01,
    epochs=100,
    batch_size=32,
    random_state=SEED
)

print("\nTraining custom Linear SVM...")

svm.fit(X_train, y_train)

# ---------------------------------------------------------
# 7. VALIDATION PREDICTIONS
# ---------------------------------------------------------

y_pred = svm.predict(X_val)

# Convert labels back to 0 and 1 for evaluation.
y_val_binary = np.where(y_val == 1, 1, 0)
y_pred_binary = np.where(y_pred == 1, 1, 0)

# ---------------------------------------------------------
# 8. EVALUATION METRICS
# ---------------------------------------------------------

metrics = {
    "accuracy": accuracy_score(y_val_binary, y_pred_binary),
    "precision": precision_score(
        y_val_binary,
        y_pred_binary,
        zero_division=0
    ),
    "recall": recall_score(
        y_val_binary,
        y_pred_binary,
        zero_division=0
    ),
    "macro_f1": f1_score(
        y_val_binary,
        y_pred_binary,
        average="macro",
        zero_division=0
    )
}

print("\nCUSTOM LINEAR SVM RESULTS")
print("=" * 50)

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_val_binary,
        y_pred_binary,
        zero_division=0
    )
)

# ---------------------------------------------------------
# 9. CONFUSION MATRIX
# ---------------------------------------------------------

cm = confusion_matrix(
    y_val_binary,
    y_pred_binary
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))

plt.imshow(cm)

plt.title("Custom Linear SVM - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Irrelevant", "Relevant"])
plt.yticks([0, 1], ["Irrelevant", "Relevant"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "svm_confusion_matrix.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 10. TRAINING LOSS CURVE
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, len(svm.loss_history) + 1),
    svm.loss_history
)

plt.xlabel("Epoch")
plt.ylabel("Objective Loss")
plt.title("Custom Linear SVM Training Loss")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "svm_training_loss.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 11. SAVE MODEL AND EXPERIMENT INFORMATION
# ---------------------------------------------------------

joblib.dump(
    {
        "weights": svm.weights,
        "bias": svm.bias,
        "tfidf_vectorizer": tfidf_vectorizer,
        "scaler": scaler
    },
    OUTPUT_DIR / "custom_linear_svm.joblib"
)

with open(
    OUTPUT_DIR / "svm_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

pd.DataFrame({
    "epoch": range(1, len(svm.loss_history) + 1),
    "loss": svm.loss_history
}).to_csv(
    OUTPUT_DIR / "svm_loss_history.csv",
    index=False
)

print("\nSaved C5 outputs in:", OUTPUT_DIR)

print("\nC5 CUSTOM LINEAR SVM TRAINING COMPLETED")
