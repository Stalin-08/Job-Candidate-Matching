
import sys
import json
import random
import numpy as np
import pandas as pd

from pathlib import Path
from gensim.models import Word2Vec

from sklearn.feature_extraction.text import TfidfVectorizer


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "c4"

sys.path.insert(0, str(SRC_DIR))

from skill_matching.skill_matcher import calculate_skill_match

SEED = 42

# Word2Vec configuration
W2V_DIMENSION = 50
W2V_WINDOW = 3
W2V_EPOCHS = 100

# Hybrid weights are selected using validation MAP.
HYBRID_WEIGHTS = np.arange(0.0, 1.01, 0.1)

TOP_K_VALUES = [5, 10, 20]

random.seed(SEED)
np.random.seed(SEED)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD DATA
# =========================================================

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("=" * 70)
print("C4 DOCUMENT RANKING ENGINE")
print("=" * 70)

print("Training pairs:", len(train_df))
print("Validation pairs:", len(val_df))
print("Test pairs:", len(test_df))


# =========================================================
# 3. VERIFY CANDIDATE SPLIT
# =========================================================

train_candidates = set(train_df["candidate_id"])
val_candidates = set(val_df["candidate_id"])
test_candidates = set(test_df["candidate_id"])

assert train_candidates.isdisjoint(val_candidates)
assert train_candidates.isdisjoint(test_candidates)
assert val_candidates.isdisjoint(test_candidates)

print("\nCandidate split verification: PASSED")
print("Training candidates:", len(train_candidates))
print("Validation candidates:", len(val_candidates))
print("Test candidates:", len(test_candidates))


# =========================================================
# 4. PREPARE TRAINING TEXT
# =========================================================

train_cv_texts = (
    train_df[["candidate_id", "cv_text"]]
    .drop_duplicates("candidate_id")["cv_text"]
    .fillna("")
    .astype(str)
    .tolist()
)

train_jd_texts = (
    train_df[["job_id", "job_description"]]
    .drop_duplicates("job_id")["job_description"]
    .fillna("")
    .astype(str)
    .tolist()
)

# Use training CVs and JDs only to fit the representations.
tfidf_training_corpus = train_cv_texts + train_jd_texts


# =========================================================
# 5. TRAIN TF-IDF REPRESENTATION
# =========================================================

tfidf_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1,
    max_features=10000,
    sublinear_tf=True
)

tfidf_vectorizer.fit(tfidf_training_corpus)

print("\nTF-IDF vocabulary size:",
      len(tfidf_vectorizer.vocabulary_))


# =========================================================
# 6. TOKENIZATION AND WORD2VEC TRAINING
# =========================================================

def tokenize(text):
    """
    Apply the same tokenization during training and inference.
    """
    return str(text).lower().split()


tokenized_train_cvs = [
    tokenize(text)
    for text in train_cv_texts
]

word2vec_model = Word2Vec(
    sentences=tokenized_train_cvs,
    vector_size=W2V_DIMENSION,
    window=W2V_WINDOW,
    min_count=1,
    workers=1,
    sg=1,                  # Skip-gram
    seed=SEED,
    epochs=W2V_EPOCHS
)

word2vec_model.save(
    str(OUTPUT_DIR / "c4_skipgram_50_window3.model")
)

print("Word2Vec vocabulary size:",
      len(word2vec_model.wv))


# =========================================================
# 7. TF-IDF WEIGHTS FOR WORD2VEC POOLING
# =========================================================

# Fit a separate word-level TF-IDF vectorizer.
# It uses the same lowercase whitespace tokens as Word2Vec.

word2vec_tfidf_vectorizer = TfidfVectorizer(
    tokenizer=str.split,
    preprocessor=None,
    token_pattern=None,
    lowercase=False,
    use_idf=True,
    norm=None
)

word2vec_tfidf_vectorizer.fit(
    [" ".join(tokenize(text))
     for text in tfidf_training_corpus]
)

w2v_tfidf_vocabulary = (
    word2vec_tfidf_vectorizer.vocabulary_
)

print("Word2Vec TF-IDF vocabulary size:",
      len(w2v_tfidf_vocabulary))


# =========================================================
# 8. WORD2VEC DOCUMENT REPRESENTATION
# =========================================================

def get_word2vec_vector(text, weighted=False):
    """
    Convert a document into a Word2Vec vector.

    weighted=False:
        Mean pooling of available word vectors.

    weighted=True:
        TF-IDF-weighted mean pooling.

    OOV tokens are ignored because they do not have
    learned Word2Vec embeddings.
    """

    tokens = tokenize(text)

    # Keep only tokens present in Word2Vec vocabulary.
    valid_tokens = [
        token for token in tokens
        if token in word2vec_model.wv
    ]

    if not valid_tokens:
        return np.zeros(W2V_DIMENSION, dtype=float)

    vectors = np.array([
        word2vec_model.wv[token]
        for token in valid_tokens
    ])

    if not weighted:
        return vectors.mean(axis=0)

    # Obtain document-specific TF-IDF weights.
    normalized_text = " ".join(tokens)

    tfidf_row = (
        word2vec_tfidf_vectorizer
        .transform([normalized_text])
    )

    feature_names = (
        word2vec_tfidf_vectorizer
        .get_feature_names_out()
    )

    token_weights = {}

    for feature_index, weight in zip(
        tfidf_row.indices,
        tfidf_row.data
    ):
        token = feature_names[feature_index]
        token_weights[token] = float(weight)

    weights = np.array([
        token_weights.get(token, 0.0)
        for token in valid_tokens
    ])

    if weights.sum() == 0:
        return vectors.mean(axis=0)

    return np.average(
        vectors,
        axis=0,
        weights=weights
    )


# =========================================================
# 9. COSINE SIMILARITY FUNCTION
# =========================================================

def row_cosine_similarity(a, b):
    """
    Calculate cosine similarity between corresponding rows.
    """

    numerator = np.sum(a * b, axis=1)

    denominator = (
        np.linalg.norm(a, axis=1)
        * np.linalg.norm(b, axis=1)
    )

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0
    )


# =========================================================
# 10. CALCULATE ALL MATCHING SCORES
# =========================================================

def calculate_scores(df):

    results = df[
        [
            "candidate_id",
            "job_id",
            "candidate_family",
            "job_family",
            "cv_text",
            "job_description",
            "relevance_label"
        ]
    ].copy()

    results["cv_text"] = (
        results["cv_text"].fillna("").astype(str)
    )

    results["job_description"] = (
        results["job_description"]
        .fillna("")
        .astype(str)
    )

    # -----------------------------------------------------
    # A. TF-IDF COSINE SIMILARITY
    # -----------------------------------------------------

    cv_tfidf = tfidf_vectorizer.transform(
        results["cv_text"]
    )

    jd_tfidf = tfidf_vectorizer.transform(
        results["job_description"]
    )

    results["tfidf_score"] = np.asarray(
        cv_tfidf.multiply(jd_tfidf).sum(axis=1)
    ).ravel()

    # -----------------------------------------------------
    # B. WORD2VEC MEAN POOLING
    # -----------------------------------------------------

    cv_mean = np.vstack([
        get_word2vec_vector(text, weighted=False)
        for text in results["cv_text"]
    ])

    jd_mean = np.vstack([
        get_word2vec_vector(text, weighted=False)
        for text in results["job_description"]
    ])

    results["word2vec_mean_score"] = (
        row_cosine_similarity(cv_mean, jd_mean)
    )

    # -----------------------------------------------------
    # C. WORD2VEC TF-IDF-WEIGHTED MEAN POOLING
    # -----------------------------------------------------

    cv_weighted = np.vstack([
        get_word2vec_vector(text, weighted=True)
        for text in results["cv_text"]
    ])

    jd_weighted = np.vstack([
        get_word2vec_vector(text, weighted=True)
        for text in results["job_description"]
    ])

    results["word2vec_weighted_score"] = (
        row_cosine_similarity(cv_weighted, jd_weighted)
    )

    # -----------------------------------------------------
    # D. C3 SKILL MATCHING
    # -----------------------------------------------------

    skill_scores = []

    for _, row in results.iterrows():

        match = calculate_skill_match(
            row["cv_text"],
            row["job_description"]
        )

        skill_scores.append(
            float(match["match_score"]) / 100.0
        )

    results["skill_score"] = skill_scores

    return results


# =========================================================
# 11. CALCULATE VALIDATION AND TEST SCORES
# =========================================================

print("\nCalculating validation scores...")

validation_results = calculate_scores(val_df)

print("Calculating test scores...")

test_results = calculate_scores(test_df)


# =========================================================
# 12. RANKING METRICS
# =========================================================

def calculate_ranking_metrics(group, score_column):

    group = group.sort_values(
        score_column,
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    relevance = group["relevance_label"].to_numpy(
        dtype=int
    )

    total_relevant = int(relevance.sum())

    if total_relevant == 0:
        return None

    metrics = {}

    # -----------------------------------------------------
    # Precision@K and Recall@K
    # -----------------------------------------------------

    for k in TOP_K_VALUES:

        top_k = relevance[:k]

        metrics[f"precision_at_{k}"] = (
            top_k.sum() / min(k, len(relevance))
        )

        metrics[f"recall_at_{k}"] = (
            top_k.sum() / total_relevant
        )

    # -----------------------------------------------------
    # Average Precision
    # -----------------------------------------------------

    cumulative_relevant = np.cumsum(relevance)

    ranks = np.arange(1, len(relevance) + 1)

    precision_at_rank = cumulative_relevant / ranks

    average_precision = (
        np.sum(precision_at_rank * relevance)
        / total_relevant
    )

    metrics["MAP"] = average_precision

    # -----------------------------------------------------
    # NDCG@10
    # -----------------------------------------------------

    k = 10

    top_relevance = relevance[:k]

    discounts = np.log2(
        np.arange(2, len(top_relevance) + 2)
    )

    dcg = np.sum(
        top_relevance / discounts
    )

    ideal_relevance = np.sort(relevance)[::-1][:k]

    ideal_discounts = np.log2(
        np.arange(2, len(ideal_relevance) + 2)
    )

    idcg = np.sum(
        ideal_relevance / ideal_discounts
    )

    metrics["NDCG_at_10"] = (
        dcg / idcg if idcg > 0 else 0.0
    )

    # -----------------------------------------------------
    # Mean Reciprocal Rank
    # -----------------------------------------------------

    relevant_positions = np.where(relevance == 1)[0]

    metrics["MRR"] = (
        1.0 / (relevant_positions[0] + 1)
        if len(relevant_positions) > 0
        else 0.0
    )

    return metrics


def evaluate_ranking(df, score_column, model_name):

    per_job_metrics = []

    for job_id, group in df.groupby("job_id"):

        metrics = calculate_ranking_metrics(
            group,
            score_column
        )

        if metrics is not None:

            metrics["job_id"] = job_id
            metrics["model"] = model_name

            per_job_metrics.append(metrics)

    per_job_df = pd.DataFrame(per_job_metrics)

    metric_columns = [
        "precision_at_5",
        "recall_at_5",
        "precision_at_10",
        "recall_at_10",
        "precision_at_20",
        "recall_at_20",
        "MAP",
        "NDCG_at_10",
        "MRR"
    ]

    averages = (
        per_job_df[metric_columns]
        .mean()
        .to_dict()
    )

    averages["model"] = model_name

    return averages, per_job_df


# =========================================================
# 13. SELECT WORD2VEC + SKILLS HYBRID WEIGHTS
# =========================================================

print("\nSelecting Word2Vec + Skills hybrid weights...")

w2v_weight_experiments = []

for skill_weight in HYBRID_WEIGHTS:

    semantic_weight = 1.0 - skill_weight

    validation_results["w2v_hybrid_candidate"] = (
        semantic_weight
        * validation_results["word2vec_mean_score"]
        + skill_weight
        * validation_results["skill_score"]
    )

    average_metrics, _ = evaluate_ranking(
        validation_results,
        "w2v_hybrid_candidate",
        "Word2Vec Mean + Skills"
    )

    w2v_weight_experiments.append({
        "skill_weight": float(skill_weight),
        "semantic_weight": float(semantic_weight),
        "MAP": average_metrics["MAP"],
        "NDCG_at_10": average_metrics["NDCG_at_10"],
        "MRR": average_metrics["MRR"]
    })

w2v_weight_df = pd.DataFrame(
    w2v_weight_experiments
)

best_w2v_row = w2v_weight_df.sort_values(
    ["MAP", "NDCG_at_10", "MRR"],
    ascending=False
).iloc[0]

best_w2v_skill_weight = float(
    best_w2v_row["skill_weight"]
)

best_w2v_semantic_weight = float(
    best_w2v_row["semantic_weight"]
)

print("\nSelected Word2Vec hybrid weights:")
print("Word2Vec semantic weight:",
      best_w2v_semantic_weight)
print("Skill weight:",
      best_w2v_skill_weight)


# =========================================================
# 14. SELECT TF-IDF + SKILLS HYBRID WEIGHTS
# =========================================================

print("\nSelecting TF-IDF + Skills hybrid weights...")

tfidf_weight_experiments = []

for skill_weight in HYBRID_WEIGHTS:

    tfidf_weight = 1.0 - skill_weight

    validation_results["tfidf_hybrid_candidate"] = (
        tfidf_weight
        * validation_results["tfidf_score"]
        + skill_weight
        * validation_results["skill_score"]
    )

    average_metrics, _ = evaluate_ranking(
        validation_results,
        "tfidf_hybrid_candidate",
        "TF-IDF + Skills"
    )

    tfidf_weight_experiments.append({
        "skill_weight": float(skill_weight),
        "tfidf_weight": float(tfidf_weight),
        "MAP": average_metrics["MAP"],
        "NDCG_at_10": average_metrics["NDCG_at_10"],
        "MRR": average_metrics["MRR"]
    })

tfidf_weight_df = pd.DataFrame(
    tfidf_weight_experiments
)

best_tfidf_row = tfidf_weight_df.sort_values(
    ["MAP", "NDCG_at_10", "MRR"],
    ascending=False
).iloc[0]

best_tfidf_skill_weight = float(
    best_tfidf_row["skill_weight"]
)

best_tfidf_weight = float(
    best_tfidf_row["tfidf_weight"]
)

print("\nSelected TF-IDF hybrid weights:")
print("TF-IDF weight:", best_tfidf_weight)
print("Skill weight:", best_tfidf_skill_weight)


# =========================================================
# 15. CREATE FINAL HYBRID SCORES
# =========================================================

for df in [validation_results, test_results]:

    # Main semantic hybrid model.
    df["w2v_hybrid_score"] = (
        best_w2v_semantic_weight
        * df["word2vec_mean_score"]
        + best_w2v_skill_weight
        * df["skill_score"]
    )

    # Additional lexical hybrid comparison.
    df["tfidf_hybrid_score"] = (
        best_tfidf_weight
        * df["tfidf_score"]
        + best_tfidf_skill_weight
        * df["skill_score"]
    )


# =========================================================
# 16. COMPARE ALL MODELS ON TEST DATA
# =========================================================

model_definitions = {
    "TF-IDF": "tfidf_score",
    "Word2Vec Mean": "word2vec_mean_score",
    "Word2Vec TF-IDF Weighted": "word2vec_weighted_score",
    "Hybrid Word2Vec + Skills": "w2v_hybrid_score",
    "Hybrid TF-IDF + Skills": "tfidf_hybrid_score"
}

comparison_results = []
per_job_results = []

for model_name, score_column in model_definitions.items():

    average_metrics, job_metrics = evaluate_ranking(
        test_results,
        score_column,
        model_name
    )

    comparison_results.append(average_metrics)
    per_job_results.append(job_metrics)

comparison_df = pd.DataFrame(comparison_results)

per_job_df = pd.concat(
    per_job_results,
    ignore_index=True
)


# =========================================================
# 17. GENERATE RANKED CANDIDATE RESULTS
# =========================================================

ranking_results = []

for model_name, score_column in model_definitions.items():

    for job_id, group in test_results.groupby("job_id"):

        ranked = group.sort_values(
            score_column,
            ascending=False,
            kind="mergesort"
        ).copy()

        ranked["rank"] = np.arange(
            1,
            len(ranked) + 1
        )

        ranked["model"] = model_name
        ranked["ranking_score"] = ranked[score_column]

        ranking_results.append(
            ranked[
                [
                    "model",
                    "job_id",
                    "candidate_id",
                    "candidate_family",
                    "job_family",
                    "rank",
                    "ranking_score",
                    "tfidf_score",
                    "word2vec_mean_score",
                    "word2vec_weighted_score",
                    "skill_score",
                    "w2v_hybrid_score",
                    "tfidf_hybrid_score",
                    "relevance_label"
                ]
            ]
        )

ranking_df = pd.concat(
    ranking_results,
    ignore_index=True
)


# =========================================================
# 18. TOP-10 ERROR ANALYSIS FOR TWO JOBS
# =========================================================

selected_jobs = sorted(
    test_results["job_id"].unique()
)[:2]

error_analysis = []

for job_id in selected_jobs:

    group = test_results[
        test_results["job_id"] == job_id
    ].copy()

    ranked = group.sort_values(
        "w2v_hybrid_score",
        ascending=False,
        kind="mergesort"
    ).copy()

    ranked["rank"] = np.arange(
        1,
        len(ranked) + 1
    )

    top10 = ranked.head(10)

    for _, row in top10.iterrows():

        if row["relevance_label"] == 1:

            error_reason = (
                "Correct ranking: relevant candidate "
                "appears in top 10."
            )

        elif row["skill_score"] > 0:

            error_reason = (
                "False positive: partial skill overlap "
                "may have increased the score."
            )

        elif row["word2vec_mean_score"] > 0:

            error_reason = (
                "False positive: semantic similarity "
                "may have increased the score."
            )

        else:

            error_reason = (
                "False positive: low matching evidence "
                "was still ranked in the top 10."
            )

        error_analysis.append({
            "job_id": job_id,
            "candidate_id": row["candidate_id"],
            "candidate_family": row["candidate_family"],
            "rank": int(row["rank"]),
            "word2vec_score": row["word2vec_mean_score"],
            "skill_score": row["skill_score"],
            "hybrid_score": row["w2v_hybrid_score"],
            "relevance_label": int(row["relevance_label"]),
            "analysis": error_reason
        })

    # Also record relevant candidates missed from top 10.
    missed_relevant = ranked[
        (ranked["relevance_label"] == 1)
        & (ranked["rank"] > 10)
    ]

    for _, row in missed_relevant.head(10).iterrows():

        error_analysis.append({
            "job_id": job_id,
            "candidate_id": row["candidate_id"],
            "candidate_family": row["candidate_family"],
            "rank": int(row["rank"]),
            "word2vec_score": row["word2vec_mean_score"],
            "skill_score": row["skill_score"],
            "hybrid_score": row["w2v_hybrid_score"],
            "relevance_label": 1,
            "analysis": (
                "False negative at top 10: relevant candidate "
                "was ranked below the shortlist cutoff."
            )
        })

error_df = pd.DataFrame(error_analysis)


# =========================================================
# 19. SAVE OUTPUT FILES
# =========================================================

ranking_df.to_csv(
    OUTPUT_DIR / "c4_ranking_results.csv",
    index=False
)

comparison_df.to_csv(
    OUTPUT_DIR / "c4_ranking_metrics.csv",
    index=False
)

per_job_df.to_csv(
    OUTPUT_DIR / "c4_per_job_metrics.csv",
    index=False
)

w2v_weight_df.to_csv(
    OUTPUT_DIR / "c4_word2vec_hybrid_weight_experiments.csv",
    index=False
)

tfidf_weight_df.to_csv(
    OUTPUT_DIR / "c4_tfidf_hybrid_weight_experiments.csv",
    index=False
)

error_df.to_csv(
    OUTPUT_DIR / "c4_top10_error_analysis.csv",
    index=False
)


# =========================================================
# 20. SAVE EXPERIMENT CONFIGURATION
# =========================================================

config = {
    "random_seed": SEED,

    "word2vec_architecture": "Skip-gram",

    "word2vec_dimensions": W2V_DIMENSION,

    "word2vec_window": W2V_WINDOW,

    "word2vec_epochs": W2V_EPOCHS,

    "word2vec_min_count": 1,

    "word2vec_workers": 1,

    "word2vec_training_data": (
        "Unique training CV corpus only"
    ),

    "tfidf_training_data": (
        "Unique training CVs and JDs"
    ),

    "word2vec_hybrid": {
        "semantic_weight": best_w2v_semantic_weight,
        "skill_weight": best_w2v_skill_weight,
        "selection_metric": "Validation MAP"
    },

    "tfidf_hybrid": {
        "tfidf_weight": best_tfidf_weight,
        "skill_weight": best_tfidf_skill_weight,
        "selection_metric": "Validation MAP"
    },

    "final_evaluation_data": (
        "Held-out test candidates"
    ),

    "relevance_definition": (
        "Same job family proxy label"
    )
}

with open(
    OUTPUT_DIR / "c4_configuration.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )


# =========================================================
# 21. DISPLAY FINAL RESULTS
# =========================================================

print("\n" + "=" * 70)
print("C4 RANKING MODEL COMPARISON — TEST SET")
print("=" * 70)

print(
    comparison_df.round(4).to_string(index=False)
)

print("\nPer-job ranking metrics:")

print(
    per_job_df.round(4).to_string(index=False)
)

print("\nSelected Word2Vec + Skills hybrid weights:")

print(
    "Word2Vec semantic:",
    best_w2v_semantic_weight
)

print(
    "Skill matching:",
    best_w2v_skill_weight
)

print("\nTop 10 candidates for the first job:")

print(
    ranking_df[
        (ranking_df["model"] == "Hybrid Word2Vec + Skills")
        & (ranking_df["job_id"] == selected_jobs[0])
    ].head(10).to_string(index=False)
)

print("\nTop-10 error analysis:")

print(
    error_df.to_string(index=False)
)

print("\nSaved C4 outputs in:", OUTPUT_DIR)

print("\nC4 DOCUMENT RANKING COMPLETED")
