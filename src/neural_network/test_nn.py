
import sys
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from gensim.models import Word2Vec
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = DATA_DIR / "c6"
C4_DIR = DATA_DIR / "c4"
OUTPUT_DIR = MODEL_DIR / "test"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC_DIR))

from skill_matching.skill_matcher import calculate_skill_match

SEED = 42
DEVICE = torch.device("cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)

print("=" * 70)
print("C6 - WORD2VEC + TF-IDF NEURAL NETWORK: FINAL TEST")
print("=" * 70)

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("\nTraining records:", len(train_df))
print("Test records:", len(test_df))

assert set(train_df["candidate_id"]).isdisjoint(
    set(test_df["candidate_id"])
), "Candidate leakage detected!"

print("Candidate-level split verification: PASSED")

# ---------------------------------------------------------
# 3. LOAD PREPROCESSING AND WORD2VEC
# ---------------------------------------------------------

preprocessing = joblib.load(
    MODEL_DIR / "nn_preprocessing.joblib"
)

tfidf_vectorizer = preprocessing["tfidf_vectorizer"]
scaler = preprocessing["scaler"]

word2vec_path = Path(preprocessing["word2vec_path"])

word2vec = Word2Vec.load(str(word2vec_path))
embedding_size = word2vec.wv.vector_size

print("\nTF-IDF vocabulary:", len(tfidf_vectorizer.vocabulary_))
print("Word2Vec dimensions:", embedding_size)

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
        return np.zeros(embedding_size, dtype=np.float32)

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
# 5. RECREATE EXACT TRAINING FEATURES
# ---------------------------------------------------------

def create_features(df):

    cv_texts = df["cv_text"].fillna("").astype(str).tolist()
    jd_texts = df["job_description"].fillna("").astype(str).tolist()

    # TF-IDF features
    cv_matrix = tfidf_vectorizer.transform(cv_texts)
    jd_matrix = tfidf_vectorizer.transform(jd_texts)

    difference = abs(cv_matrix - jd_matrix)
    similarity_features = cv_matrix.multiply(jd_matrix)

    # Word2Vec embeddings
    cv_embeddings = np.vstack([
        document_vector(text) for text in cv_texts
    ])

    jd_embeddings = np.vstack([
        document_vector(text) for text in jd_texts
    ])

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

        skill_scores.append(
            result["match_score"] / 100.0
        )

    skill_scores = np.array(skill_scores).reshape(-1, 1)

    # Engineered TF-IDF features
    text_similarity = np.asarray(
        similarity_features.sum(axis=1)
    ).reshape(-1, 1)

    text_difference = np.asarray(
        difference.sum(axis=1)
    ).reshape(-1, 1)

    # Same numeric feature order as training
    numeric_features = np.hstack([
        skill_scores,
        text_similarity,
        text_difference,
        embedding_similarity
    ])

    # Use training-fitted scaler only
    numeric_features = scaler.transform(numeric_features)

    # Same feature order as train_nn.py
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

    return combined_features


print("\nPreparing held-out test features...")

X_test = create_features(test_df)
X_test = X_test.toarray().astype(np.float32)

y_test = test_df["relevance_label"].to_numpy().astype(int)

print("Test feature shape:", X_test.shape)

# ---------------------------------------------------------
# 6. LOAD NEURAL NETWORK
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


checkpoint = torch.load(
    MODEL_DIR / "job_matching_nn.pth",
    map_location=DEVICE,
    weights_only=False
)

input_size = checkpoint["input_size"]
hidden_size = checkpoint["hidden_size"]
dropout = checkpoint["dropout"]

assert X_test.shape[1] == input_size, (
    f"Feature mismatch! Model expects {input_size}, "
    f"but test data has {X_test.shape[1]} features."
)

assert checkpoint["embedding_size"] == embedding_size, (
    "Word2Vec embedding dimension mismatch!"
)

model = JobMatchingNN(
    input_size=input_size,
    hidden_size=hidden_size,
    dropout=dropout
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nNeural network loaded successfully.")
print("Input features:", input_size)
print("Word2Vec dimensions:", embedding_size)
print("Hidden neurons:", hidden_size)

# ---------------------------------------------------------
# 7. PREDICT TEST DATA
# ---------------------------------------------------------

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

with torch.no_grad():

    logits = model(X_test_tensor)

    probabilities = torch.sigmoid(
        logits
    ).cpu().numpy().ravel()

predictions = (probabilities >= 0.5).astype(int)

# ---------------------------------------------------------
# 8. EVALUATE HELD-OUT TEST PERFORMANCE
# ---------------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

print("\n" + "=" * 65)
print("C6 FINAL TEST RESULTS - WORD2VEC + TF-IDF NN")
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
        predictions,
        labels=[0, 1],
        target_names=["Not Relevant", "Relevant"],
        zero_division=0
    )
)

# ---------------------------------------------------------
# 9. SAVE TEST METRICS
# ---------------------------------------------------------

metrics = {
    "model": "Word2Vec + TF-IDF Feed Forward Neural Network",
    "evaluation": "Held-out test set",
    "random_seed": SEED,
    "test_records": int(len(test_df)),
    "input_features": int(input_size),
    "word2vec_dimensions": int(embedding_size),
    "hidden_size": int(hidden_size),
    "dropout": float(dropout),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "macro_f1": float(macro_f1),
    "confusion_matrix": cm.tolist()
}

metrics_path = OUTPUT_DIR / "test_metrics.json"

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

# ---------------------------------------------------------
# 10. SAVE TEST PREDICTIONS
# ---------------------------------------------------------

prediction_df = test_df[
    ["candidate_id", "job_id", "relevance_label"]
].copy()

prediction_df["predicted_relevance"] = predictions
prediction_df["relevance_probability"] = probabilities

prediction_path = OUTPUT_DIR / "test_predictions.csv"

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("\nSaved files:")
print(metrics_path)
print(prediction_path)

print("\nC6 WORD2VEC + TF-IDF TEST EVALUATION COMPLETED.")
