
import sys
import json
import time
import random
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from gensim.models import Word2Vec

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

from scipy.sparse import hstack, csr_matrix

# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
C4_DIR = DATA_DIR / "c4"
OUTPUT_DIR = DATA_DIR / "c6"

sys.path.insert(0, str(SRC_DIR))

from skill_matching.skill_matcher import calculate_skill_match

SEED = 42

LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 100
HIDDEN_SIZE = 128
DROPOUT = 0.2
WEIGHT_DECAY = 0.0001
PATIENCE = 12

W2V_PATH = C4_DIR / "c4_skipgram_50_window3.model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cpu")

print("=" * 70)
print("C6 - WORD2VEC + TF-IDF FEED-FORWARD NEURAL NETWORK")
print("=" * 70)

print("PyTorch version:", torch.__version__)
print("Device:", DEVICE)

# ---------------------------------------------------------
# 2. LOAD DATA AND WORD2VEC
# ---------------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

print("\nTraining records:", len(train_df))
print("Validation records:", len(val_df))

assert set(train_df["candidate_id"]).isdisjoint(
    set(val_df["candidate_id"])
), "Candidate leakage detected!"

print("Candidate-level split verification: PASSED")

if not W2V_PATH.exists():
    raise FileNotFoundError(f"Word2Vec model not found: {W2V_PATH}")

word2vec = Word2Vec.load(str(W2V_PATH))
EMBEDDING_SIZE = word2vec.wv.vector_size

print("Word2Vec model loaded.")
print("Embedding dimensions:", EMBEDDING_SIZE)

# ---------------------------------------------------------
# 3. FIT TF-IDF ON TRAINING TEXT ONLY
# ---------------------------------------------------------

train_cv_texts = (
    train_df["cv_text"].fillna("").astype(str).tolist()
)

train_jd_texts = (
    train_df["job_description"].fillna("").astype(str).tolist()
)

tfidf_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

tfidf_vectorizer.fit(train_cv_texts + train_jd_texts)

print(
    "\nTF-IDF vocabulary size:",
    len(tfidf_vectorizer.vocabulary_)
)

# ---------------------------------------------------------
# 4. WORD2VEC DOCUMENT REPRESENTATION
# ---------------------------------------------------------

def tokenize(text):
    return str(text).lower().split()


def document_vector(text):
    tokens = tokenize(text)

    valid_tokens = [
        token for token in tokens
        if token in word2vec.wv
    ]

    if not valid_tokens:
        return np.zeros(EMBEDDING_SIZE, dtype=np.float32)

    vectors = np.array([
        word2vec.wv[token]
        for token in valid_tokens
    ], dtype=np.float32)

    return vectors.mean(axis=0)


def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# ---------------------------------------------------------
# 5. FEATURE ENGINEERING
# ---------------------------------------------------------

def create_features(df, fit_scaler=False, scaler=None):

    cv_texts = df["cv_text"].fillna("").astype(str).tolist()
    jd_texts = df["job_description"].fillna("").astype(str).tolist()

    # TF-IDF representations
    cv_matrix = tfidf_vectorizer.transform(cv_texts)
    jd_matrix = tfidf_vectorizer.transform(jd_texts)

    # TF-IDF pairwise features
    difference = abs(cv_matrix - jd_matrix)
    similarity_features = cv_matrix.multiply(jd_matrix)

    # Word2Vec document embeddings
    cv_embeddings = np.vstack([
        document_vector(text) for text in cv_texts
    ])

    jd_embeddings = np.vstack([
        document_vector(text) for text in jd_texts
    ])

    # Word2Vec pairwise features
    embedding_product = cv_embeddings * jd_embeddings
    embedding_difference = np.abs(
        cv_embeddings - jd_embeddings
    )

    embedding_similarity = np.array([
        cosine_similarity(cv_vec, jd_vec)
        for cv_vec, jd_vec in zip(
            cv_embeddings, jd_embeddings
        )
    ]).reshape(-1, 1)

    # Skill matching
    skill_scores = []

    for cv_text, jd_text in zip(cv_texts, jd_texts):
        result = calculate_skill_match(cv_text, jd_text)
        skill_scores.append(result["match_score"] / 100.0)

    skill_scores = np.array(skill_scores).reshape(-1, 1)

    # TF-IDF engineered features
    text_similarity = np.asarray(
        similarity_features.sum(axis=1)
    ).reshape(-1, 1)

    text_difference = np.asarray(
        difference.sum(axis=1)
    ).reshape(-1, 1)

    # Numeric features
    numeric_features = np.hstack([
        skill_scores,
        text_similarity,
        text_difference,
        embedding_similarity
    ])

    # Fit scaler only on training data
    if fit_scaler:
        scaler = StandardScaler()
        numeric_features = scaler.fit_transform(numeric_features)
    else:
        if scaler is None:
            raise ValueError("A fitted scaler is required.")

        numeric_features = scaler.transform(numeric_features)

    # Combine sparse TF-IDF and dense Word2Vec features
    combined_features = hstack([
        cv_matrix,
        jd_matrix,
        similarity_features,
        difference,
        csr_matrix(cv_embeddings),
        csr_matrix(jd_embeddings),
        csr_matrix(embedding_product),
        csr_matrix(embedding_difference),
        csr_matrix(numeric_features)
    ]).tocsr()

    return combined_features, scaler


# ---------------------------------------------------------
# 6. CREATE TRAINING AND VALIDATION FEATURES
# ---------------------------------------------------------

print("\nCreating training features...")

X_train, scaler = create_features(
    train_df,
    fit_scaler=True
)

print("\nCreating validation features...")

X_val, _ = create_features(
    val_df,
    fit_scaler=False,
    scaler=scaler
)

X_train = X_train.toarray().astype(np.float32)
X_val = X_val.toarray().astype(np.float32)

y_train = train_df["relevance_label"].to_numpy().astype(np.float32)
y_val = val_df["relevance_label"].to_numpy().astype(np.float32)

print("\nFeature preparation completed.")
print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_val.shape)

assert X_train.shape[1] == X_val.shape[1]

# ---------------------------------------------------------
# 7. PYTORCH TENSORS AND DATALOADER
# ---------------------------------------------------------

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)

y_train_tensor = torch.tensor(
    y_train.reshape(-1, 1), dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val.reshape(-1, 1), dtype=torch.float32
)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

# ---------------------------------------------------------
# 8. FEED-FORWARD NEURAL NETWORK
# ---------------------------------------------------------

class JobMatchingNN(nn.Module):

    def __init__(self, input_size, hidden_size=128, dropout=0.2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.network(x)


input_size = X_train.shape[1]

model = JobMatchingNN(
    input_size=input_size,
    hidden_size=HIDDEN_SIZE,
    dropout=DROPOUT
).to(DEVICE)

print("\nNeural network architecture:")
print(model)

# ---------------------------------------------------------
# 9. LOSS FUNCTION AND OPTIMIZER
# ---------------------------------------------------------

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# ---------------------------------------------------------
# 10. TRAINING AND VALIDATION
# ---------------------------------------------------------

train_losses = []
val_losses = []
train_f1_history = []
val_f1_history = []

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0
best_model_state = None

start_time = time.time()

print("\nStarting neural network training...")

for epoch in range(MAX_EPOCHS):

    model.train()
    running_train_loss = 0.0

    train_actual = []
    train_predictions = []

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        logits = model(batch_X)
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        running_train_loss += loss.item() * batch_X.size(0)

        probabilities = torch.sigmoid(logits)
        predicted = (probabilities >= 0.5).float()

        train_actual.extend(batch_y.numpy().ravel())
        train_predictions.extend(
            predicted.detach().numpy().ravel()
        )

    epoch_train_loss = running_train_loss / len(train_dataset)

    epoch_train_f1 = f1_score(
        train_actual,
        train_predictions,
        average="macro",
        zero_division=0
    )

    model.eval()

    with torch.no_grad():
        val_logits = model(X_val_tensor)

        val_loss = criterion(
            val_logits,
            y_val_tensor
        ).item()

        val_probabilities = torch.sigmoid(val_logits)

        val_predictions = (
            val_probabilities >= 0.5
        ).float().numpy().ravel()

    epoch_val_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0
    )

    train_losses.append(epoch_train_loss)
    val_losses.append(val_loss)
    train_f1_history.append(epoch_train_f1)
    val_f1_history.append(epoch_val_f1)

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    else:
        patience_counter += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
            f"Train Loss: {epoch_train_loss:.5f} | "
            f"Validation Loss: {val_loss:.5f} | "
            f"Train Macro-F1: {epoch_train_f1:.4f} | "
            f"Validation Macro-F1: {epoch_val_f1:.4f}"
        )

    if patience_counter >= PATIENCE:
        print(
            f"\nEarly stopping triggered at epoch {epoch + 1}."
        )
        break

training_time = time.time() - start_time

if best_model_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_model_state)
model.eval()

print("\nTraining completed.")
print(f"Training time: {training_time:.3f} seconds")
print("Best epoch:", best_epoch)
print(f"Best validation loss: {best_val_loss:.5f}")

# ---------------------------------------------------------
# 11. FINAL VALIDATION EVALUATION
# ---------------------------------------------------------

with torch.no_grad():
    val_logits = model(X_val_tensor)
    val_probabilities = torch.sigmoid(
        val_logits
    ).numpy().ravel()

val_predictions = (val_probabilities >= 0.5).astype(int)

accuracy = accuracy_score(y_val, val_predictions)
precision = precision_score(
    y_val, val_predictions, zero_division=0
)
recall = recall_score(
    y_val, val_predictions, zero_division=0
)
macro_f1 = f1_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

cm = confusion_matrix(
    y_val,
    val_predictions,
    labels=[0, 1]
)

print("\n" + "=" * 65)
print("C6 WORD2VEC + TF-IDF NEURAL NETWORK RESULTS")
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
        y_val,
        val_predictions,
        target_names=["Not Relevant", "Relevant"],
        zero_division=0
    )
)

# ---------------------------------------------------------
# 12. LEARNING CURVES
# ---------------------------------------------------------

plt.figure(figsize=(9, 5))
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.axvline(
    best_epoch - 1,
    linestyle="--",
    label="Best Epoch"
)
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("C6 Word2Vec + TF-IDF Neural Network - Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "nn_loss_curve.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(train_f1_history, label="Training Macro-F1")
plt.plot(val_f1_history, label="Validation Macro-F1")
plt.xlabel("Epoch")
plt.ylabel("Macro-F1")
plt.title("C6 Word2Vec + TF-IDF Neural Network - Macro-F1")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "nn_f1_curve.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 13. SAVE MODEL AND PREPROCESSING
# ---------------------------------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": input_size,
        "hidden_size": HIDDEN_SIZE,
        "dropout": DROPOUT,
        "seed": SEED,
        "embedding_size": EMBEDDING_SIZE
    },
    OUTPUT_DIR / "job_matching_nn.pth"
)

joblib.dump(
    {
        "tfidf_vectorizer": tfidf_vectorizer,
        "scaler": scaler,
        "word2vec_path": str(W2V_PATH),
        "embedding_size": EMBEDDING_SIZE,
        "feature_version": "tfidf_word2vec_v2"
    },
    OUTPUT_DIR / "nn_preprocessing.joblib"
)

metrics = {
    "model": "Word2Vec + TF-IDF Feed Forward Neural Network",
    "random_seed": SEED,
    "input_features": int(input_size),
    "word2vec_dimensions": EMBEDDING_SIZE,
    "word2vec_model": W2V_PATH.name,
    "hidden_size": HIDDEN_SIZE,
    "dropout": DROPOUT,
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "weight_decay": WEIGHT_DECAY,
    "max_epochs": MAX_EPOCHS,
    "best_epoch": best_epoch,
    "patience": PATIENCE,
    "training_time_seconds": training_time,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "macro_f1": float(macro_f1),
    "best_validation_loss": float(best_val_loss),
    "confusion_matrix": cm.tolist()
}

with open(
    OUTPUT_DIR / "nn_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

pd.DataFrame({
    "epoch": range(1, len(train_losses) + 1),
    "train_loss": train_losses,
    "validation_loss": val_losses,
    "train_macro_f1": train_f1_history,
    "validation_macro_f1": val_f1_history
}).to_csv(
    OUTPUT_DIR / "nn_learning_history.csv",
    index=False
)

prediction_df = val_df[
    ["candidate_id", "job_id", "relevance_label"]
].copy()

prediction_df["predicted_relevance"] = val_predictions
prediction_df["relevance_probability"] = val_probabilities

prediction_df.to_csv(
    OUTPUT_DIR / "nn_validation_predictions.csv",
    index=False
)

print("\nSaved C6 outputs in:", OUTPUT_DIR)
print("\nC6 WORD2VEC + TF-IDF TRAINING COMPLETED")
