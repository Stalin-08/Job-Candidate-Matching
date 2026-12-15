
import sys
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
# 4. CREATE TRAINING AND VALIDATION FEATURES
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


# ---------------------------------------------------------
# 5. LAMBDA EXPERIMENTS
# ---------------------------------------------------------

lambda_values = [
    0,
    0.0001,
    0.01,
    1.0
]

results = []
loss_curves = {}

for lambda_value in lambda_values:

    print("\n" + "=" * 55)
    print("Testing lambda:", lambda_value)

    model = LinearSVM(
        learning_rate=0.01,
        lambda_param=lambda_value,
        epochs=100,
        batch_size=32,
        random_state=SEED
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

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

    final_loss = model.loss_history[-1]

    weight_norm = np.linalg.norm(
        model.weights
    )

    results.append({
        "lambda": lambda_value,
        "final_training_loss": final_loss,
        "weight_norm": weight_norm,
        "validation_accuracy": accuracy,
        "validation_macro_f1": macro_f1
    })

    loss_curves[lambda_value] = (
        model.loss_history
    )

    print("Final training loss:", round(final_loss, 6))
    print("Weight norm:", round(weight_norm, 6))
    print("Validation accuracy:", round(accuracy, 4))
    print("Validation macro-F1:", round(macro_f1, 4))


# ---------------------------------------------------------
# 6. SAVE RESULTS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "lambda_experiment_results.csv",
    index=False
)

print("\nLAMBDA COMPARISON")

print(
    results_df.to_string(index=False)
)


# ---------------------------------------------------------
# 7. PLOT LOSS CURVES
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

for lambda_value, losses in loss_curves.items():

    plt.plot(
        range(1, len(losses) + 1),
        losses,
        label=f"Lambda = {lambda_value}"
    )

plt.xlabel("Epoch")
plt.ylabel("Objective Loss")

plt.title(
    "SVM L2 Regularization Comparison"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "lambda_comparison.png",
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# 8. SAVE EXPERIMENT SUMMARY
# ---------------------------------------------------------

print("\nSaved results in:", OUTPUT_DIR)

print("LAMBDA EXPERIMENT COMPLETED")
