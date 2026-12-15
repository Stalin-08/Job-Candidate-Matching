
import sys
import json
import time
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "c5" / "test"

sys.path.insert(0, str(SRC_DIR))

from svm.linear_svm import LinearSVM
from skill_matching.skill_matcher import calculate_skill_match


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEED = 42
LEARNING_RATE = 0.01
LAMBDA = 0.01
EPOCHS = 200
BATCH_SIZE = 32

TARGET_COLUMN = "relevance_label"
EXPECTED_FEATURES = 9059

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("=" * 65)
print("C5 - CUSTOM LINEAR SVM: FINAL TEST EVALUATION")
print("=" * 65)

print("Training pairs:", len(train_df))
print("Test pairs:", len(test_df))

# Check candidate-level separation
assert set(train_df["candidate_id"]).isdisjoint(
    set(test_df["candidate_id"])
), "Candidate leakage detected!"

if TARGET_COLUMN not in train_df.columns:
    raise ValueError(f"Missing target column: {TARGET_COLUMN}")

if TARGET_COLUMN not in test_df.columns:
    raise ValueError(f"Missing target column: {TARGET_COLUMN}")


# --------------------------------------------------
# 2. FIT TF-IDF ON TRAINING TEXT ONLY
# --------------------------------------------------

train_cv_texts = (
    train_df["cv_text"].fillna("").astype(str).tolist()
)

train_jd_texts = (
    train_df["job_description"].fillna("").astype(str).tolist()
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1,
    max_features=10000,
    sublinear_tf=True
)

vectorizer.fit(train_cv_texts + train_jd_texts)

print("\nTF-IDF vocabulary size:", len(vectorizer.vocabulary_))


# --------------------------------------------------
# 3. FEATURE CREATION
# Same pipeline as train_svm.py
# --------------------------------------------------

def create_features(df, scaler=None, fit_scaler=False):

    cv_vectors = vectorizer.transform(
        df["cv_text"].fillna("").astype(str)
    )

    jd_vectors = vectorizer.transform(
        df["job_description"].fillna("").astype(str)
    )

    # Element-wise product
    product_features = cv_vectors.multiply(jd_vectors)

    # Absolute difference
    difference_features = abs(cv_vectors - jd_vectors)

    # Skill matching
    skill_scores = []

    for _, row in df.iterrows():

        result = calculate_skill_match(
            str(row["cv_text"]),
            str(row["job_description"])
        )

        skill_scores.append(
            result["match_score"] / 100.0
        )

    skill_scores = np.asarray(
        skill_scores,
        dtype=float
    ).reshape(-1, 1)

    # Text similarity
    text_similarity = np.asarray(
        product_features.sum(axis=1)
    ).reshape(-1, 1)

    # Text difference
    text_difference = np.asarray(
        difference_features.sum(axis=1)
    ).reshape(-1, 1)

    # Three numeric engineered features
    numeric_features = np.hstack([
        skill_scores,
        text_similarity,
        text_difference
    ])

    # Fit scaler only on training data
    if fit_scaler:

        scaler = StandardScaler()

        numeric_features = scaler.fit_transform(
            numeric_features
        )

    else:

        if scaler is None:
            raise ValueError(
                "A fitted scaler is required for test data."
            )

        numeric_features = scaler.transform(
            numeric_features
        )

    # Combine text and numeric features
    X = hstack([
        cv_vectors,
        jd_vectors,
        product_features,
        difference_features,
        csr_matrix(numeric_features)
    ]).tocsr()

    # IMPORTANT:
    # Custom LinearSVM expects a dense NumPy array.
    X = X.toarray().astype(np.float64)

    return X, scaler


# --------------------------------------------------
# 4. PREPARE TRAIN AND TEST FEATURES
# --------------------------------------------------

print("\nPreparing training features...")

X_train, scaler = create_features(
    train_df,
    fit_scaler=True
)

print("Preparing test features...")

X_test, _ = create_features(
    test_df,
    scaler=scaler,
    fit_scaler=False
)

y_train = train_df[TARGET_COLUMN].to_numpy()
y_test = test_df[TARGET_COLUMN].to_numpy()

# Convert labels from 0/1 to -1/+1
y_train_svm = np.where(
    y_train == 1,
    1,
    -1
)

print("\nFeature preparation completed.")

print("Training feature shape:", X_train.shape)
print("Test feature shape:", X_test.shape)

# Validate feature count
if X_train.shape[1] != EXPECTED_FEATURES:
    raise ValueError(
        f"Expected {EXPECTED_FEATURES} features, "
        f"but received {X_train.shape[1]}."
    )

assert X_train.shape[1] == X_test.shape[1]

print("\nTraining label distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTest label distribution:")
print(pd.Series(y_test).value_counts().sort_index())


# --------------------------------------------------
# 5. TRAIN CUSTOM LINEAR SVM
# --------------------------------------------------

model = LinearSVM(
    learning_rate=LEARNING_RATE,
    lambda_param=LAMBDA,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    random_state=SEED
)

print("\nTraining custom Linear SVM...")

start_time = time.time()

model.fit(
    X_train,
    y_train_svm
)

training_time = time.time() - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.3f} seconds")


# --------------------------------------------------
# 6. EVALUATE ON HELD-OUT TEST SET
# --------------------------------------------------

predictions = model.predict(X_test)

predictions = np.asarray(
    predictions
).reshape(-1)

# Convert -1/+1 to 0/1
predictions_binary = np.where(
    predictions == 1,
    1,
    0
)

accuracy = accuracy_score(
    y_test,
    predictions_binary
)

precision = precision_score(
    y_test,
    predictions_binary,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions_binary,
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    predictions_binary,
    average="macro",
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    predictions_binary,
    labels=[0, 1]
)

print("\n" + "=" * 65)
print("FINAL TEST RESULTS - CUSTOM LINEAR SVM")
print("=" * 65)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro-F1:  {macro_f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions_binary,
        labels=[0, 1],
        target_names=[
            "Not Relevant",
            "Relevant"
        ],
        zero_division=0
    )
)


# --------------------------------------------------
# 7. SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "Custom Linear SVM",
    "learning_rate": LEARNING_RATE,
    "lambda": LAMBDA,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "random_seed": SEED,
    "training_time_seconds": float(training_time),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "macro_f1": float(macro_f1),
    "confusion_matrix": cm.tolist(),
    "train_samples": len(train_df),
    "test_samples": len(test_df),
    "feature_count": int(X_train.shape[1]),
    "target_column": TARGET_COLUMN
}

with open(
    OUTPUT_DIR / "test_metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# --------------------------------------------------
# 8. SAVE PREDICTIONS
# --------------------------------------------------

predictions_df = test_df[
    ["candidate_id", "job_id", TARGET_COLUMN]
].copy()

predictions_df["predicted_relevance"] = predictions_binary

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 9. COMPLETION
# --------------------------------------------------

print("\nSaved files:")

print(OUTPUT_DIR / "test_metrics.json")
print(OUTPUT_DIR / "test_predictions.csv")

print("\nC5 TEST EVALUATION COMPLETED.")
