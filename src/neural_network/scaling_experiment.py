
import sys
import json
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from scipy.sparse import hstack, csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "c6" / "scaling_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT / "src"))
from skill_matching.skill_matcher import calculate_skill_match

SEED = 42
LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 100
HIDDEN_SIZE = 128
DROPOUT = 0.2
WEIGHT_DECAY = 0.0001
PATIENCE = 12

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

class JobMatchingNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_SIZE, 1)
        )

    def forward(self, x):
        return self.network(x)

print("=" * 70)
print("C6 - FEATURE SCALING SENSITIVITY EXPERIMENT")
print("=" * 70)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

assert set(train_df.candidate_id).isdisjoint(
    set(val_df.candidate_id)
), "Candidate leakage detected!"

print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Candidate-level split verification: PASSED")

# Fit TF-IDF on training text only
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

vectorizer.fit(
    train_df.cv_text.fillna("").astype(str).tolist()
    + train_df.job_description.fillna("").astype(str).tolist()
)

def build_features(df):
    cv = vectorizer.transform(
        df.cv_text.fillna("").astype(str)
    )
    jd = vectorizer.transform(
        df.job_description.fillna("").astype(str)
    )

    difference = abs(cv - jd)
    product = cv.multiply(jd)

    skill_scores = []
    for _, row in df.iterrows():
        result = calculate_skill_match(
            str(row["cv_text"]),
            str(row["job_description"])
        )
        skill_scores.append(result["match_score"] / 100.0)

    skill_scores = np.array(skill_scores).reshape(-1, 1)
    similarity = np.asarray(product.sum(axis=1)).reshape(-1, 1)
    text_difference = np.asarray(difference.sum(axis=1)).reshape(-1, 1)

    numeric = np.hstack([
        skill_scores,
        similarity,
        text_difference
    ])

    return cv, jd, product, difference, numeric

print("\nBuilding features...")
train_parts = build_features(train_df)
val_parts = build_features(val_df)

# Fit scaler using training numeric features only
scaler = StandardScaler()
scaled_train_numeric = scaler.fit_transform(train_parts[4])
scaled_val_numeric = scaler.transform(val_parts[4])

def combine_features(parts, numeric):
    return hstack([
        parts[0],
        parts[1],
        parts[2],
        parts[3],
        csr_matrix(numeric)
    ]).toarray().astype(np.float32)

y_train = train_df.relevance_label.to_numpy().astype(np.float32)
y_val = val_df.relevance_label.to_numpy().astype(np.float32)

def run_experiment(name, train_numeric, val_numeric):
    print(f"\nRunning: {name}")
    set_seed()

    X_train = combine_features(train_parts, train_numeric)
    X_val = combine_features(val_parts, val_numeric)

    print("Feature shape:", X_train.shape)

    train_dataset = TensorDataset(
        torch.tensor(X_train),
        torch.tensor(y_train.reshape(-1, 1))
    )

    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    model = JobMatchingNN(X_train.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    X_val_tensor = torch.tensor(X_val)
    y_val_tensor = torch.tensor(y_val.reshape(-1, 1))

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    start = time.time()

    for epoch in range(MAX_EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_X)

        train_loss = total_loss / len(train_dataset)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = criterion(
                val_logits, y_val_tensor
            ).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            best_state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}: "
                f"Train loss={train_loss:.5f}, "
                f"Validation loss={val_loss:.5f}"
            )

        if patience_counter >= PATIENCE:
            print("Early stopping at epoch", epoch + 1)
            break

    training_time = time.time() - start
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        probabilities = torch.sigmoid(
            model(X_val_tensor)
        ).numpy().ravel()

    predictions = (probabilities >= 0.5).astype(int)

    results = {
        "experiment": name,
        "accuracy": float(accuracy_score(y_val, predictions)),
        "precision": float(precision_score(
            y_val, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_val, predictions, zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_val, predictions, average="macro",
            zero_division=0
        )),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "training_time_seconds": training_time,
        "confusion_matrix": confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).tolist()
    }

    print("Accuracy:", round(results["accuracy"], 4))
    print("Macro-F1:", round(results["macro_f1"], 4))
    print("Best epoch:", best_epoch)
    print("Training time:", round(training_time, 3), "seconds")
    print("Confusion matrix:", results["confusion_matrix"])

    return results

# Experiment A: StandardScaler applied to three numeric features
scaled_results = run_experiment(
    "Scaled numeric features",
    scaled_train_numeric,
    scaled_val_numeric
)

# Experiment B: Original numeric features, no scaling
unscaled_results = run_experiment(
    "Unscaled numeric features",
    train_parts[4],
    val_parts[4]
)

results = [scaled_results, unscaled_results]

pd.DataFrame(results).drop(
    columns=["confusion_matrix"]
).to_csv(
    OUTPUT_DIR / "scaling_comparison.csv",
    index=False
)

with open(OUTPUT_DIR / "scaling_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 70)
print("SCALING EXPERIMENT COMPLETED")
print("=" * 70)
print(pd.DataFrame(results).drop(columns=["confusion_matrix"]).to_string(index=False))
print("\nResults saved in:", OUTPUT_DIR)
