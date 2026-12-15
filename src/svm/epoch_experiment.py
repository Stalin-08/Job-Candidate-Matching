
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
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
print("C5 - EPOCH TUNING EXPERIMENT")
print("=" * 65)

print("Training records:", len(train_df))
print("Validation records:", len(val_df))

# ---------------------------------------------------------
# 2. FIT TF-IDF ON TRAINING DATA ONLY
# ---------------------------------------------------------

tfidf_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

tfidf_vectorizer.fit(
    train_df["cv_text"].fillna("").astype(str).tolist()
    + train_df["job_description"].fillna("").astype(str).tolist()
)

print("TF-IDF vocabulary:", len(tfidf_vectorizer.vocabulary_))

# ---------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------

def create_features(df, scaler=None, fit_scaler=False):

    cv_matrix = tfidf_vectorizer.transform(
        df["cv_text"].fillna("").astype(str)
    )

    jd_matrix = tfidf_vectorizer.transform(
        df["job_description"].fillna("").astype(str)
    )

    difference = abs(cv_matrix - jd_matrix)

    similarity_features = cv_matrix.multiply(jd_matrix)

    skill_scores = []

    for _, row in df.iterrows():

        result = calculate_skill_match(
            str(row["cv_text"]),
            str(row["job_description"])
        )

        skill_scores.append(result["match_score"] / 100.0)

    skill_scores = np.array(skill_scores).reshape(-1, 1)

    text_similarity = np.asarray(
        similarity_features.sum(axis=1)
    ).reshape(-1, 1)

    text_difference = np.asarray(
        difference.sum(axis=1)
    ).reshape(-1, 1)

    numeric_features = np.hstack([
        skill_scores,
        text_similarity,
        text_difference
    ])

    if fit_scaler:
        scaler = StandardScaler()
        numeric_features = scaler.fit_transform(numeric_features)
    else:
        numeric_features = scaler.transform(numeric_features)

    X = hstack([
        cv_matrix,
        jd_matrix,
        similarity_features,
        difference,
        csr_matrix(numeric_features)
    ]).tocsr()

    return X, scaler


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

y_val_binary = (y_val == 1).astype(int)

print("Feature count:", X_train.shape[1])

# ---------------------------------------------------------
# 4. EPOCH EXPERIMENT
# ---------------------------------------------------------

EPOCH_VALUES = [50, 100, 200]

results = []
loss_histories = {}

for epoch_count in EPOCH_VALUES:

    print("\n" + "-" * 55)
    print(f"Training custom SVM with {epoch_count} epochs")
    print("-" * 55)

    svm = LinearSVM(
        learning_rate=0.01,
        lambda_param=0.01,
        epochs=epoch_count,
        batch_size=32,
        random_state=SEED
    )

    start_time = time.perf_counter()

    svm.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    predictions = svm.predict(X_val)
    predictions_binary = (predictions == 1).astype(int)

    accuracy = accuracy_score(
        y_val_binary, predictions_binary
    )

    precision = precision_score(
        y_val_binary, predictions_binary,
        zero_division=0
    )

    recall = recall_score(
        y_val_binary, predictions_binary,
        zero_division=0
    )

    macro_f1 = f1_score(
        y_val_binary, predictions_binary,
        average="macro",
        zero_division=0
    )

    final_loss = svm.loss_history[-1]

    loss_histories[epoch_count] = svm.loss_history

    results.append({
        "epochs": epoch_count,
        "final_training_loss": final_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "training_time_seconds": training_time
    })

    print(f"Final training loss: {final_loss:.6f}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation precision: {precision:.4f}")
    print(f"Validation recall: {recall:.4f}")
    print(f"Validation macro-F1: {macro_f1:.4f}")
    print(f"Training time: {training_time:.3f} seconds")

# ---------------------------------------------------------
# 5. DISPLAY AND SAVE RESULTS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("EPOCH TUNING RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "epoch_experiment_results.csv",
    index=False
)

# ---------------------------------------------------------
# 6. PLOT LOSS CURVES
# ---------------------------------------------------------

plt.figure(figsize=(9, 6))

for epoch_count, losses in loss_histories.items():

    plt.plot(
        range(1, len(losses) + 1),
        losses,
        label=f"{epoch_count} epochs"
    )

plt.xlabel("Epoch")
plt.ylabel("Training Objective Loss")
plt.title("Custom SVM - Epoch Tuning Loss Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "epoch_tuning_loss_curves.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 7. SAVE LOSS HISTORY
# ---------------------------------------------------------

loss_rows = []

for epoch_count, losses in loss_histories.items():

    for epoch, loss in enumerate(losses, start=1):

        loss_rows.append({
            "configured_epochs": epoch_count,
            "epoch": epoch,
            "loss": loss
        })

pd.DataFrame(loss_rows).to_csv(
    OUTPUT_DIR / "epoch_loss_history.csv",
    index=False
)

print("\nSaved files:")
print("epoch_experiment_results.csv")
print("epoch_tuning_loss_curves.png")
print("epoch_loss_history.csv")

print("\nEPOCH TUNING COMPLETED")
