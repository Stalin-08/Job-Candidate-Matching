
import sys
import json
import time
import random
import numpy as np
import pandas as pd

from pathlib import Path
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DATA = ROOT / "data" / "processed" / "c7"
OUTPUT = DATA / "svm"

OUTPUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))

from svm.linear_svm import LinearSVM

SEED = 42
CLASSES = [0, 1, 2]
CLASS_NAMES = ["Negative", "Neutral", "Positive"]

random.seed(SEED)
np.random.seed(SEED)

print("=" * 70)
print("C7 - CUSTOM LINEAR SVM SENTIMENT CLASSIFICATION")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA / "feedback_train.csv")
val_df = pd.read_csv(DATA / "feedback_validation.csv")
test_df = pd.read_csv(DATA / "feedback_test.csv")

assert set(train_df.feedback_text).isdisjoint(
    set(val_df.feedback_text)
)
assert set(train_df.feedback_text).isdisjoint(
    set(test_df.feedback_text)
)
assert set(val_df.feedback_text).isdisjoint(
    set(test_df.feedback_text)
)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

y_train = train_df.sentiment_label.to_numpy()
y_val = val_df.sentiment_label.to_numpy()
y_test = test_df.sentiment_label.to_numpy()

train_text = train_df.clean_text.fillna("").astype(str).tolist()
val_text = val_df.clean_text.fillna("").astype(str).tolist()
test_text = test_df.clean_text.fillna("").astype(str).tolist()

# --------------------------------------------------
# 2. TF-IDF REPRESENTATION
# --------------------------------------------------

print("\nCreating TF-IDF features...")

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
print("TF-IDF feature shape:", X_train_tfidf.shape)

# --------------------------------------------------
# 3. WORD2VEC REPRESENTATION
# --------------------------------------------------

print("\nTraining Word2Vec on training feedback only...")

tokenized_train = [
    text.split() for text in train_text
]

word2vec = Word2Vec(
    sentences=tokenized_train,
    vector_size=50,
    window=3,
    min_count=1,
    sg=1,
    workers=1,
    seed=SEED,
    epochs=100
)

def document_vector(text, model):
    tokens = text.split()

    vectors = [
        model.wv[token]
        for token in tokens
        if token in model.wv
    ]

    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0).astype(np.float32)

X_train_w2v = np.vstack([
    document_vector(text, word2vec)
    for text in train_text
])

X_val_w2v = np.vstack([
    document_vector(text, word2vec)
    for text in val_text
])

X_test_w2v = np.vstack([
    document_vector(text, word2vec)
    for text in test_text
])

print("Word2Vec vocabulary:", len(word2vec.wv))
print("Word2Vec feature shape:", X_train_w2v.shape)

word2vec.save(str(OUTPUT / "sentiment_word2vec.model"))

# --------------------------------------------------
# 4. ONE-VS-REST CUSTOM SVM
# --------------------------------------------------

def train_ovr_svm(X_train, y_train, X_val, y_val, X_test, y_test, name):

    print("\n" + "=" * 65)
    print("Training:", name)
    print("=" * 65)

    models = {}
    start = time.time()

    for class_id in CLASSES:

        print(f"\nTraining class {class_id}: {CLASS_NAMES[class_id]}")

        binary_y = np.where(y_train == class_id, 1, -1)

        model = LinearSVM(
            learning_rate=0.01,
            lambda_param=0.01,
            epochs=100,
            batch_size=32,
            random_state=SEED
        )

        model.fit(X_train, binary_y)
        models[class_id] = model

    training_time = time.time() - start

    # Stack one decision score per class.
    def get_predictions(X):
        scores = np.column_stack([
            models[class_id].decision_function(X)
            for class_id in CLASSES
        ])
        return np.argmax(scores, axis=1)

    val_predictions = get_predictions(X_val)
    test_predictions = get_predictions(X_test)

    def evaluate(y_true, predictions, split_name):
        return {
            "representation": name,
            "split": split_name,
            "accuracy": float(accuracy_score(y_true, predictions)),
            "precision_macro": float(
                precision_score(
                    y_true, predictions,
                    average="macro", zero_division=0
                )
            ),
            "recall_macro": float(
                recall_score(
                    y_true, predictions,
                    average="macro", zero_division=0
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_true, predictions,
                    average="macro", zero_division=0
                )
            )
        }

    val_metrics = evaluate(y_val, val_predictions, "validation")
    test_metrics = evaluate(y_test, test_predictions, "test")

    test_metrics["training_time_seconds"] = training_time

    print("\nValidation results:")
    print(json.dumps(val_metrics, indent=4))

    print("\nTest results:")
    print(json.dumps(test_metrics, indent=4))

    print("\nTest confusion matrix:")
    print(confusion_matrix(y_test, test_predictions, labels=CLASSES))

    print("\nTest classification report:")
    print(classification_report(
        y_test,
        test_predictions,
        labels=CLASSES,
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    return val_metrics, test_metrics, models, test_predictions


# --------------------------------------------------
# 5. RUN BOTH REPRESENTATIONS
# --------------------------------------------------

experiments = [
    (
        "TF-IDF",
        X_train_tfidf,
        X_val_tfidf,
        X_test_tfidf
    ),
    (
        "Word2Vec",
        X_train_w2v,
        X_val_w2v,
        X_test_w2v
    )
]

all_validation = []
all_test = []

for name, X_train, X_val, X_test in experiments:

    val_metrics, test_metrics, models, predictions = train_ovr_svm(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        name
    )

    all_validation.append(val_metrics)
    all_test.append(test_metrics)

    # Save the predictions for error analysis.
    prediction_df = test_df[
        ["feedback_id", "feedback_text", "sentiment", "sentiment_label"]
    ].copy()

    prediction_df["predicted_sentiment_label"] = predictions

    prediction_df.to_csv(
        OUTPUT / f"{name.lower()}_test_predictions.csv",
        index=False
    )

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

pd.DataFrame(all_validation).to_csv(
    OUTPUT / "svm_validation_metrics.csv",
    index=False
)

pd.DataFrame(all_test).to_csv(
    OUTPUT / "svm_test_metrics.csv",
    index=False
)

print("\n" + "=" * 70)
print("C7 CUSTOM SVM EXPERIMENT COMPLETED")
print("=" * 70)

print("\nValidation comparison:")
print(pd.DataFrame(all_validation).to_string(index=False))

print("\nTest comparison:")
print(pd.DataFrame(all_test).to_string(index=False))

print("\nOutputs saved in:", OUTPUT)
