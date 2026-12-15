
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "c7"
OUTPUT = DATA / "neural_network"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HIDDEN_SIZE = 64
PATIENCE = 12

CLASSES = [0, 1, 2]
CLASS_NAMES = ["Negative", "Neutral", "Positive"]

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

set_seed()
DEVICE = torch.device("cpu")

print("=" * 70)
print("C7 - FEED-FORWARD NEURAL NETWORK SENTIMENT CLASSIFICATION")
print("=" * 70)
print("PyTorch:", torch.__version__)
print("Device:", DEVICE)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA / "feedback_train.csv")
val_df = pd.read_csv(DATA / "feedback_validation.csv")
test_df = pd.read_csv(DATA / "feedback_test.csv")

assert set(train_df.feedback_text).isdisjoint(val_df.feedback_text)
assert set(train_df.feedback_text).isdisjoint(test_df.feedback_text)
assert set(val_df.feedback_text).isdisjoint(test_df.feedback_text)

train_text = train_df.clean_text.fillna("").astype(str).tolist()
val_text = val_df.clean_text.fillna("").astype(str).tolist()
test_text = test_df.clean_text.fillna("").astype(str).tolist()

y_train = train_df.sentiment_label.to_numpy()
y_val = val_df.sentiment_label.to_numpy()
y_test = test_df.sentiment_label.to_numpy()

print("\nTraining:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

# --------------------------------------------------
# 2. TF-IDF FEATURES
# --------------------------------------------------

print("\nPreparing TF-IDF features...")

tfidf = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=5000,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(train_text).toarray()
X_val_tfidf = tfidf.transform(val_text).toarray()
X_test_tfidf = tfidf.transform(test_text).toarray()

print("TF-IDF vocabulary:", len(tfidf.vocabulary_))

# --------------------------------------------------
# 3. WORD2VEC FEATURES
# --------------------------------------------------

print("\nTraining Word2Vec on training feedback only...")

word2vec = Word2Vec(
    sentences=[text.split() for text in train_text],
    vector_size=50,
    window=3,
    min_count=1,
    sg=1,
    workers=1,
    seed=SEED,
    epochs=100
)

def document_vector(text):
    vectors = [
        word2vec.wv[token]
        for token in text.split()
        if token in word2vec.wv
    ]

    if not vectors:
        return np.zeros(50, dtype=np.float32)

    return np.mean(vectors, axis=0).astype(np.float32)

X_train_w2v = np.vstack([document_vector(t) for t in train_text])
X_val_w2v = np.vstack([document_vector(t) for t in val_text])
X_test_w2v = np.vstack([document_vector(t) for t in test_text])

word2vec.save(str(OUTPUT / "sentiment_word2vec.model"))

# --------------------------------------------------
# 4. NEURAL NETWORK
# --------------------------------------------------

class SentimentNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_SIZE, 3)
        )

    def forward(self, x):
        return self.network(x)


def train_experiment(name, X_train, X_val, X_test):

    print("\n" + "=" * 65)
    print("Training:", name)
    print("=" * 65)

    set_seed()

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    dataset = TensorDataset(X_train_tensor, y_train_tensor)

    generator = torch.Generator().manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    model = SentimentNN(X_train.shape[1]).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []
    start = time.time()

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_X)

        train_loss = total_loss / len(dataset)

        model.eval()

        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = criterion(val_logits, y_val_tensor).item()

            val_predictions = val_logits.argmax(dim=1).numpy()

        val_f1 = f1_score(
            y_val,
            val_predictions,
            average="macro",
            zero_division=0
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_macro_f1": val_f1
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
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
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss: {train_loss:.5f} | "
                f"Validation Loss: {val_loss:.5f} | "
                f"Validation Macro-F1: {val_f1:.4f}"
            )

        if patience_counter >= PATIENCE:
            print("Early stopping at epoch", epoch + 1)
            break

    training_time = time.time() - start

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_predictions = test_logits.argmax(dim=1).numpy()

    metrics = {
        "representation": name,
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "precision_macro": float(precision_score(
            y_test, test_predictions,
            average="macro", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_test, test_predictions,
            average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_test, test_predictions,
            average="macro", zero_division=0
        )),
        "best_epoch": best_epoch,
        "best_validation_loss": float(best_val_loss),
        "training_time_seconds": training_time,
        "confusion_matrix": confusion_matrix(
            y_test, test_predictions, labels=CLASSES
        ).tolist()
    }

    print("\nTest results:")
    print(json.dumps(metrics, indent=4))

    print("\nTest confusion matrix:")
    print(confusion_matrix(y_test, test_predictions, labels=CLASSES))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        test_predictions,
        labels=CLASSES,
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    # Save model, history and predictions
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": X_train.shape[1],
            "hidden_size": HIDDEN_SIZE,
            "seed": SEED
        },
        OUTPUT / f"{name.lower()}_sentiment_nn.pth"
    )

    pd.DataFrame(history).to_csv(
        OUTPUT / f"{name.lower()}_learning_history.csv",
        index=False
    )

    prediction_df = test_df[
        ["feedback_id", "feedback_text", "sentiment", "sentiment_label"]
    ].copy()

    prediction_df["predicted_sentiment_label"] = test_predictions

    prediction_df.to_csv(
        OUTPUT / f"{name.lower()}_test_predictions.csv",
        index=False
    )

    return metrics


# --------------------------------------------------
# 5. RUN BOTH REPRESENTATIONS
# --------------------------------------------------

tfidf_results = train_experiment(
    "TF-IDF",
    X_train_tfidf,
    X_val_tfidf,
    X_test_tfidf
)

w2v_results = train_experiment(
    "Word2Vec",
    X_train_w2v,
    X_val_w2v,
    X_test_w2v
)

# --------------------------------------------------
# 6. SAVE COMPARISON
# --------------------------------------------------

results = [tfidf_results, w2v_results]

pd.DataFrame(results).drop(
    columns=["confusion_matrix"]
).to_csv(
    OUTPUT / "nn_test_metrics.csv",
    index=False
)

with open(OUTPUT / "nn_test_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 70)
print("C7 NEURAL NETWORK EXPERIMENT COMPLETED")
print("=" * 70)

print(pd.DataFrame(results).drop(
    columns=["confusion_matrix"]
).to_string(index=False))

print("\nOutputs saved in:", OUTPUT)
