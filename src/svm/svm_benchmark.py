
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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
# 1. LOAD DATA
# ---------------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

assert set(train_df["candidate_id"]).isdisjoint(
    set(val_df["candidate_id"])
)

print("=" * 65)
print("C5 - CUSTOM SVM AND SKLEARN BENCHMARK")
print("=" * 65)

print("Training records:", len(train_df))
print("Validation records:", len(val_df))

# ---------------------------------------------------------
# 2. FIT TF-IDF ON TRAINING TEXT ONLY
# ---------------------------------------------------------

train_cv = (
    train_df["cv_text"].fillna("").astype(str)
)

train_jd = (
    train_df["job_description"].fillna("").astype(str)
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

vectorizer.fit(
    train_cv.tolist() + train_jd.tolist()
)

# ---------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------

def create_features(df, scaler=None, fit_scaler=False):

    cv = vectorizer.transform(
        df["cv_text"].fillna("").astype(str)
    )

    jd = vectorizer.transform(
        df["job_description"].fillna("").astype(str)
    )

    difference = abs(cv - jd)
    product = cv.multiply(jd)

    skill_scores = []

    for _, row in df.iterrows():

        result = calculate_skill_match(
            str(row["cv_text"]),
            str(row["job_description"])
        )

        skill_scores.append(
            result["match_score"] / 100.0
        )

    skill_scores = np.array(
        skill_scores
    ).reshape(-1, 1)

    similarity = np.asarray(
        product.sum(axis=1)
    ).reshape(-1, 1)

    difference_score = np.asarray(
        difference.sum(axis=1)
    ).reshape(-1, 1)

    numeric = np.hstack([
        skill_scores,
        similarity,
        difference_score
    ])

    if fit_scaler:
        scaler = StandardScaler()
        numeric = scaler.fit_transform(numeric)
    else:
        numeric = scaler.transform(numeric)

    X = hstack([
        cv,
        jd,
        product,
        difference,
        csr_matrix(numeric)
    ]).tocsr()

    return X, scaler


# ---------------------------------------------------------
# 4. PREPARE TRAINING AND VALIDATION DATA
# ---------------------------------------------------------

print("\nPreparing training features...")

X_train, scaler = create_features(
    train_df,
    fit_scaler=True
)

print("Preparing validation features...")

X_val, _ = create_features(
    val_df,
    scaler=scaler
)

# Convert to dense arrays for custom NumPy implementation.
X_train = X_train.toarray()
X_val = X_val.toarray()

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

# ---------------------------------------------------------
# 5. COMMON EVALUATION FUNCTION
# ---------------------------------------------------------

def evaluate_model(name, model, X, y, training_time):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    precision = precision_score(
        y,
        predictions,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        pos_label=1,
        zero_division=0
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "training_time_seconds": training_time
    }


# ---------------------------------------------------------
# 6. TRAIN CUSTOM SVM
# ---------------------------------------------------------

print("\nTraining custom SVM...")

custom_svm = LinearSVM(
    learning_rate=0.01,
    lambda_param=0.01,
    epochs=100,
    batch_size=32,
    random_state=SEED
)

start = time.perf_counter()

custom_svm.fit(X_train, y_train)

custom_time = time.perf_counter() - start

results = []

results.append(
    evaluate_model(
        "Custom Linear SVM (L2)",
        custom_svm,
        X_val,
        y_val,
        custom_time
    )
)


# ---------------------------------------------------------
# 7. SKLEARN LINEARSVC - L2 HINGE LOSS
# ---------------------------------------------------------

print("\nTraining sklearn LinearSVC (L2)...")

sklearn_l2 = LinearSVC(
    penalty="l2",
    loss="hinge",
    C=1.0,
    dual=True,
    max_iter=10000,
    random_state=SEED
)

start = time.perf_counter()

sklearn_l2.fit(X_train, y_train)

sklearn_l2_time = time.perf_counter() - start

results.append(
    evaluate_model(
        "Sklearn LinearSVC (L2 hinge)",
        sklearn_l2,
        X_val,
        y_val,
        sklearn_l2_time
    )
)


# ---------------------------------------------------------
# 8. L1 VS L2 REGULARIZATION COMPARISON
# ---------------------------------------------------------

print("\nComparing L1 and L2 regularization...")

# Use squared_hinge for both models here.
# This keeps the loss function consistent within
# the L1-versus-L2 comparison.

sklearn_l1 = LinearSVC(
    penalty="l1",
    loss="squared_hinge",
    C=1.0,
    dual=False,
    max_iter=10000,
    random_state=SEED
)

start = time.perf_counter()

sklearn_l1.fit(X_train, y_train)

sklearn_l1_time = time.perf_counter() - start

results.append(
    evaluate_model(
        "Sklearn LinearSVC (L1 squared hinge)",
        sklearn_l1,
        X_val,
        y_val,
        sklearn_l1_time
    )
)

sklearn_l2_squared = LinearSVC(
    penalty="l2",
    loss="squared_hinge",
    C=1.0,
    dual=True,
    max_iter=10000,
    random_state=SEED
)

start = time.perf_counter()

sklearn_l2_squared.fit(X_train, y_train)

sklearn_l2_squared_time = (
    time.perf_counter() - start
)

results.append(
    evaluate_model(
        "Sklearn LinearSVC (L2 squared hinge)",
        sklearn_l2_squared,
        X_val,
        y_val,
        sklearn_l2_squared_time
    )
)


# ---------------------------------------------------------
# 9. DISPLAY RESULTS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("SVM BENCHMARK RESULTS")
print("=" * 65)

print(
    results_df.round(4).to_string(index=False)
)

# ---------------------------------------------------------
# 10. COMPARE REGULARIZATION SPARSITY
# ---------------------------------------------------------

l1_nonzero = np.count_nonzero(
    sklearn_l1.coef_
)

l2_nonzero = np.count_nonzero(
    sklearn_l2_squared.coef_
)

total_features = sklearn_l1.coef_.size

print("\nREGULARIZATION SPARSITY ANALYSIS")

print("Total features:", total_features)

print("L1 non-zero weights:", l1_nonzero)

print("L2 non-zero weights:", l2_nonzero)

print(
    "L1 zero weights:",
    total_features - l1_nonzero
)

print(
    "L2 zero weights:",
    total_features - l2_nonzero
)

# ---------------------------------------------------------
# 11. SAVE RESULTS
# ---------------------------------------------------------

results_df.to_csv(
    OUTPUT_DIR / "svm_benchmark_results.csv",
    index=False
)

regularization_results = pd.DataFrame([
    {
        "regularization": "L1",
        "loss": "Squared hinge",
        "nonzero_weights": l1_nonzero,
        "zero_weights": total_features - l1_nonzero
    },
    {
        "regularization": "L2",
        "loss": "Squared hinge",
        "nonzero_weights": l2_nonzero,
        "zero_weights": total_features - l2_nonzero
    }
])

regularization_results.to_csv(
    OUTPUT_DIR / "svm_l1_l2_comparison.csv",
    index=False
)

# ---------------------------------------------------------
# 12. PLOT PERFORMANCE COMPARISON
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["model"],
    results_df["macro_f1"]
)

plt.ylabel("Macro-F1")
plt.title("Custom SVM vs Sklearn LinearSVC")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "svm_benchmark_comparison.png",
    dpi=300
)

plt.close()

print("\nSaved benchmark files in:", OUTPUT_DIR)

print("\nC5 SVM BENCHMARK COMPLETED")
