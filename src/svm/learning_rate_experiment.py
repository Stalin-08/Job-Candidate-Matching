
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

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
print("C5 - LEARNING RATE EXPERIMENT")
print("=" * 65)

print("Training records:", len(train_df))
print("Validation records:", len(val_df))

# ---------------------------------------------------------
# 2. FIT TF-IDF ON TRAINING TEXT ONLY
# ---------------------------------------------------------

train_cv = train_df["cv_text"].fillna("").astype(str)
train_jd = train_df["job_description"].fillna("").astype(str)

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

vectorizer.fit(
    train_cv.tolist() + train_jd.tolist()
)

print("TF-IDF vocabulary:", len(vectorizer.vocabulary_))

# ---------------------------------------------------------
# 3. FEATURE CREATION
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

    skill_scores = np.array(skill_scores).reshape(-1, 1)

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
# 4. PREPARE FEATURES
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

print("Feature count:", X_train.shape[1])

# ---------------------------------------------------------
# 5. LEARNING RATE EXPERIMENTS
# ---------------------------------------------------------

learning_rates = [
    0.0001,
    0.01,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0
]

LAMBDA = 0.01
EPOCHS = 100
BATCH_SIZE = 32

results = []
loss_curves = {}

for lr in learning_rates:

    print("\n" + "=" * 60)
    print("Testing learning rate:", lr)
    print("=" * 60)

    model = LinearSVM(
        learning_rate=lr,
        lambda_param=LAMBDA,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        random_state=SEED
    )

    start_time = time.perf_counter()

    try:

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        losses = np.asarray(
            model.loss_history,
            dtype=float
        )

        # Check numerical stability.
        if len(losses) == 0 or not np.all(np.isfinite(losses)):

            print("WARNING: Non-finite or missing loss detected.")

            results.append({
                "learning_rate": lr,
                "final_training_loss": np.nan,
                "validation_accuracy": np.nan,
                "validation_macro_f1": np.nan,
                "training_time_seconds": training_time,
                "status": "Numerically unstable"
            })

            continue

        predictions = model.predict(X_val)

        if not np.all(np.isfinite(predictions)):

            print("WARNING: Invalid predictions detected.")

            results.append({
                "learning_rate": lr,
                "final_training_loss": losses[-1],
                "validation_accuracy": np.nan,
                "validation_macro_f1": np.nan,
                "training_time_seconds": training_time,
                "status": "Invalid predictions"
            })

            continue

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        final_loss = losses[-1]

        loss_curves[lr] = losses.tolist()

        # Record whether loss increases substantially.
        first_loss = losses[0]
        minimum_loss = np.min(losses)
        maximum_loss = np.max(losses)

        loss_increases = (
            np.sum(np.diff(losses) > 0)
        )

        print("Initial loss:", round(first_loss, 6))
        print("Minimum loss:", round(minimum_loss, 6))
        print("Maximum loss:", round(maximum_loss, 6))
        print("Final loss:", round(final_loss, 6))

        print("Loss-increasing epochs:", loss_increases)
        print("Validation accuracy:", round(accuracy, 4))
        print("Validation macro-F1:", round(macro_f1, 4))
        print("Training time:", round(training_time, 4), "seconds")

        status = "Completed"

        if loss_increases > EPOCHS * 0.3:
            status = "Oscillating loss"

        results.append({
            "learning_rate": lr,
            "initial_training_loss": first_loss,
            "minimum_training_loss": minimum_loss,
            "maximum_training_loss": maximum_loss,
            "final_training_loss": final_loss,
            "loss_increasing_epochs": loss_increases,
            "validation_accuracy": accuracy,
            "validation_macro_f1": macro_f1,
            "training_time_seconds": training_time,
            "status": status
        })

    except (ValueError, FloatingPointError, OverflowError) as error:

        training_time = time.perf_counter() - start_time

        print("Training failed:", error)

        results.append({
            "learning_rate": lr,
            "final_training_loss": np.nan,
            "validation_accuracy": np.nan,
            "validation_macro_f1": np.nan,
            "training_time_seconds": training_time,
            "status": f"Failed: {str(error)[:150]}"
        })

# ---------------------------------------------------------
# 6. DISPLAY AND SAVE RESULTS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("LEARNING RATE COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "learning_rate_results.csv",
    index=False
)

# ---------------------------------------------------------
# 7. SAVE ALL LOSS HISTORIES
# ---------------------------------------------------------

loss_rows = []

for lr, losses in loss_curves.items():

    for epoch, loss in enumerate(losses, start=1):

        loss_rows.append({
            "learning_rate": lr,
            "epoch": epoch,
            "training_loss": loss
        })

pd.DataFrame(loss_rows).to_csv(
    OUTPUT_DIR / "learning_rate_loss_history.csv",
    index=False
)

# ---------------------------------------------------------
# 8. PLOT LOSS CURVES
# ---------------------------------------------------------

plt.figure(figsize=(11, 7))

for lr, losses in loss_curves.items():

    plt.plot(
        range(1, len(losses) + 1),
        losses,
        label=f"Learning rate = {lr}"
    )

plt.xlabel("Epoch")
plt.ylabel("Objective Loss")
plt.title("Custom SVM - Learning Rate Comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "learning_rate_comparison.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 9. PLOT VALIDATION PERFORMANCE
# ---------------------------------------------------------

valid_results = results_df.dropna(
    subset=["validation_macro_f1"]
)

if not valid_results.empty:

    plt.figure(figsize=(9, 6))

    plt.plot(
        valid_results["learning_rate"],
        valid_results["validation_macro_f1"],
        marker="o"
    )

    plt.xscale("log")
    plt.xlabel("Learning Rate (log scale)")
    plt.ylabel("Validation Macro-F1")
    plt.title("Learning Rate vs Validation Macro-F1")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "learning_rate_validation_performance.png",
        dpi=300
    )

    plt.close()

# ---------------------------------------------------------
# 10. COMPLETION
# ---------------------------------------------------------

print("\nSaved experiment files in:", OUTPUT_DIR)

print("\n1. learning_rate_results.csv")
print("2. learning_rate_loss_history.csv")
print("3. learning_rate_comparison.png")
print("4. learning_rate_validation_performance.png")

print("\nLEARNING RATE EXPERIMENT COMPLETED")
