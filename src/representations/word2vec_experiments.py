
import sys
import json
import numpy as np
import pandas as pd

from pathlib import Path
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score, average_precision_score


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "word2vec"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_DIR))

RANDOM_SEED = 42

# Required experiments
DIMENSIONS = [50, 100]
WINDOW_SIZES = [3, 5]
ARCHITECTURES = {
    "CBOW": 0,
    "Skip-gram": 1
}

EPOCHS = 100


# ==================================================
# 2. LOAD PROCESSED DATA
# ==================================================

cvs = pd.read_csv(
    DATA_DIR / "cvs_preprocessed.csv"
)

jobs = pd.read_csv(
    DATA_DIR / "job_descriptions_preprocessed.csv"
)

validation = pd.read_csv(
    DATA_DIR / "validation.csv"
)

tfidf_results = pd.read_csv(
    DATA_DIR / "tfidf_matching_results.csv"
)

print("=" * 60)
print("WORD2VEC EXPERIMENTS")
print("=" * 60)

print("CV documents:", len(cvs))
print("Job descriptions:", len(jobs))
print("Validation pairs:", len(validation))


# ==================================================
# 3. TOKENIZE PROCESSED DOCUMENTS
# ==================================================

def get_tokens(text):
    if not isinstance(text, str):
        return []

    return text.split()


cv_tokens = [
    get_tokens(text)
    for text in cvs["cv_text_clean"]
]

# Word2Vec is trained on CV documents only.
# Job descriptions are used later for evaluation.

# Create a TF-IDF weighting model using CV corpus only.
weight_vectorizer = TfidfVectorizer(
    tokenizer=str.split,
    preprocessor=None,
    token_pattern=None,
    lowercase=False
)

weight_matrix = weight_vectorizer.fit_transform(
    cvs["cv_text_clean"].fillna("")
)

vocabulary = weight_vectorizer.vocabulary_

idf_values = dict(
    zip(
        weight_vectorizer.get_feature_names_out(),
        weight_vectorizer.idf_
    )
)

print("\nCV vocabulary size:", len(vocabulary))


# ==================================================
# 4. DOCUMENT VECTOR POOLING
# ==================================================

def document_vector(tokens, model, method):
    """
    Build document vector using:
    1. Mean pooling
    2. TF-IDF-weighted mean pooling

    OOV tokens are ignored.
    """

    vectors = []
    weights = []

    for token in tokens:

        if token not in model.wv:
            continue

        vectors.append(model.wv[token])

        if method == "mean":
            weights.append(1.0)

        elif method == "tfidf_weighted":
            weights.append(
                float(idf_values.get(token, 0.0))
            )

    if not vectors:
        return np.zeros(model.vector_size)

    vectors = np.array(vectors)
    weights = np.array(weights)

    if weights.sum() == 0:
        return np.zeros(model.vector_size)

    result = np.average(
        vectors,
        axis=0,
        weights=weights
    )

    return result


# ==================================================
# 5. EVALUATE OOV WORDS
# ==================================================

def count_oov(tokens, model):
    total = len(tokens)

    if total == 0:
        return 0, 0

    unknown = sum(
        1 for token in tokens
        if token not in model.wv
    )

    return unknown, total


# ==================================================
# 6. TRAIN AND EVALUATE WORD2VEC
# ==================================================

experiment_results = []
nearest_neighbors = []
oov_results = []

all_job_text = dict(
    zip(
        jobs["job_id"],
        jobs["job_description_clean"]
    )
)

validation = validation.copy()

# Match each validation pair to processed CV and JD text.
cv_lookup = cvs.set_index("candidate_id")["cv_text_clean"].to_dict()

job_lookup = jobs.set_index("job_id")[
    "job_description_clean"
].to_dict()

validation["cv_clean"] = validation["candidate_id"].map(
    cv_lookup
)

validation["job_clean"] = validation["job_id"].map(
    job_lookup
)

if validation[["cv_clean", "job_clean"]].isna().any().any():
    raise ValueError(
        "Some validation candidates or jobs have no processed text."
    )

y_true = validation["relevance_label"].to_numpy()


for architecture, sg_value in ARCHITECTURES.items():

    for dimension in DIMENSIONS:

        for window in WINDOW_SIZES:

            print("\n" + "-" * 55)
            print(
                f"Training {architecture}: "
                f"dimension={dimension}, window={window}"
            )

            # Train Word2Vec from scratch
            model = Word2Vec(
                sentences=cv_tokens,
                vector_size=dimension,
                window=window,
                min_count=1,
                workers=1,
                sg=sg_value,
                seed=RANDOM_SEED,
                epochs=EPOCHS
            )

            model_name = (
                f"{architecture.lower().replace('-', '')}"
                f"_dim{dimension}_window{window}"
            )

            model.save(
                str(OUTPUT_DIR / f"{model_name}.model")
            )

            # --------------------------------------
            # Nearest-neighbour sanity check
            # --------------------------------------

            if "python" in model.wv:

                try:
                    neighbors = model.wv.most_similar(
                        "python",
                        topn=5
                    )

                    for word, similarity in neighbors:
                        nearest_neighbors.append({
                            "model": model_name,
                            "query_word": "python",
                            "neighbor": word,
                            "similarity": float(similarity)
                        })

                    print("Nearest words to python:")
                    print(neighbors)

                except KeyError:
                    pass

            # --------------------------------------
            # OOV analysis
            # --------------------------------------

            total_oov = 0
            total_tokens = 0

            for tokens in cv_tokens:
                unknown, total = count_oov(tokens, model)
                total_oov += unknown
                total_tokens += total

            oov_rate = (
                total_oov / total_tokens
                if total_tokens else 0
            )

            oov_results.append({
                "model": model_name,
                "total_tokens": total_tokens,
                "oov_tokens": total_oov,
                "oov_rate": oov_rate
            })

            # --------------------------------------
            # Compare pooling methods
            # --------------------------------------

            for pooling in ["mean", "tfidf_weighted"]:

                scores = []

                for _, row in validation.iterrows():

                    cv_vector = document_vector(
                        get_tokens(row["cv_clean"]),
                        model,
                        pooling
                    )

                    job_vector = document_vector(
                        get_tokens(row["job_clean"]),
                        model,
                        pooling
                    )

                    score = cosine_similarity(
                        cv_vector.reshape(1, -1),
                        job_vector.reshape(1, -1)
                    )[0][0]

                    scores.append(float(score))

                scores = np.array(scores)

                auc = roc_auc_score(
                    y_true,
                    scores
                )

                avg_precision = average_precision_score(
                    y_true,
                    scores
                )

                experiment_results.append({
                    "architecture": architecture,
                    "dimension": dimension,
                    "window": window,
                    "pooling": pooling,
                    "roc_auc": auc,
                    "average_precision": avg_precision,
                    "oov_rate": oov_rate
                })

                print(
                    f"{pooling}: "
                    f"ROC-AUC={auc:.4f}, "
                    f"AP={avg_precision:.4f}"
                )


# ==================================================
# 7. TF-IDF BASELINE COMPARISON
# ==================================================

baseline = validation[
    [
        "candidate_id",
        "job_id",
        "relevance_label"
    ]
].merge(
    tfidf_results[
        [
            "candidate_id",
            "job_id",
            "tfidf_score"
        ]
    ],
    on=["candidate_id", "job_id"],
    how="left",
    validate="one_to_one"
)

if baseline["tfidf_score"].isna().any():
    raise ValueError("Missing TF-IDF baseline scores.")

baseline_auc = roc_auc_score(
    baseline["relevance_label"],
    baseline["tfidf_score"]
)

baseline_ap = average_precision_score(
    baseline["relevance_label"],
    baseline["tfidf_score"]
)

baseline_result = {
    "architecture": "TF-IDF baseline",
    "dimension": None,
    "window": None,
    "pooling": "cosine similarity",
    "roc_auc": baseline_auc,
    "average_precision": baseline_ap,
    "oov_rate": None
}


# ==================================================
# 8. SAVE EXPERIMENT RESULTS
# ==================================================

experiment_df = pd.DataFrame(experiment_results)

comparison_df = pd.concat(
    [
        pd.DataFrame([baseline_result]),
        experiment_df
    ],
    ignore_index=True
)

neighbors_df = pd.DataFrame(nearest_neighbors)
oov_df = pd.DataFrame(oov_results)

experiment_df.to_csv(
    OUTPUT_DIR / "word2vec_experiment_results.csv",
    index=False
)

comparison_df.to_csv(
    OUTPUT_DIR / "representation_comparison.csv",
    index=False
)

neighbors_df.to_csv(
    OUTPUT_DIR / "nearest_neighbors.csv",
    index=False
)

oov_df.to_csv(
    OUTPUT_DIR / "oov_analysis.csv",
    index=False
)

summary = {
    "random_seed": RANDOM_SEED,
    "epochs": EPOCHS,
    "dimensions": DIMENSIONS,
    "window_sizes": WINDOW_SIZES,
    "architectures": list(ARCHITECTURES.keys()),
    "training_corpus": "Synthetic CV corpus",
    "oov_policy": "Ignore OOV tokens during document pooling",
    "tfidf_baseline": {
        "roc_auc": float(baseline_auc),
        "average_precision": float(baseline_ap)
    }
}

with open(
    OUTPUT_DIR / "experiment_configuration.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)


# ==================================================
# 9. DISPLAY FINAL RESULTS
# ==================================================

print("\n" + "=" * 60)
print("WORD2VEC EXPERIMENT SUMMARY")
print("=" * 60)

print("\nTF-IDF baseline:")
print("ROC-AUC:", round(baseline_auc, 4))
print("Average Precision:", round(baseline_ap, 4))

print("\nWord2Vec experiment results:")

print(
    experiment_df.sort_values(
        "average_precision",
        ascending=False
    ).round(4).to_string(index=False)
)

print("\nSaved files:")
print("- word2vec_experiment_results.csv")
print("- representation_comparison.csv")
print("- nearest_neighbors.csv")
print("- oov_analysis.csv")
print("- experiment_configuration.json")
print("- Eight trained Word2Vec models")

print("\nC2 WORD2VEC EXPERIMENTS COMPLETED")
