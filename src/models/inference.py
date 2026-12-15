
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from gensim.models import Word2Vec
from scipy.sparse import hstack, csr_matrix

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"

C4_DIR = DATA_DIR / "c4"
C6_DIR = DATA_DIR / "c6"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from skill_matching.skill_matcher import calculate_skill_match


# --------------------------------------------------
# 2. NEURAL NETWORK ARCHITECTURE
# --------------------------------------------------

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


# --------------------------------------------------
# 3. LOAD MODELS AND PREPROCESSORS
# --------------------------------------------------

class JobCandidateMatcher:

    def __init__(self):

        print("Loading trained models...")

        self.cvs = pd.read_csv(
            SYNTHETIC_DIR / "cvs.csv"
        )

        self.cvs["cv_text"] = (
            self.cvs["cv_text"].fillna("").astype(str)
        )

        # C4 configuration
        with open(
            C4_DIR / "c4_configuration.json",
            "r",
            encoding="utf-8"
        ) as file:
            self.config = json.load(file)

        self.semantic_weight = self.config[
            "word2vec_hybrid"
        ]["semantic_weight"]

        self.skill_weight = self.config[
            "word2vec_hybrid"
        ]["skill_weight"]

        # C4 Word2Vec model
        self.word2vec = Word2Vec.load(
            str(C4_DIR / "c4_skipgram_50_window3.model")
        )

        self.embedding_size = self.word2vec.wv.vector_size

        # C6 preprocessing
        preprocessing = joblib.load(
            C6_DIR / "nn_preprocessing.joblib"
        )

        if preprocessing.get("feature_version") != "tfidf_word2vec_v2":
            raise ValueError(
                "Unexpected C6 feature version. "
                "Retrain the revised C6 model first."
            )

        self.vectorizer = preprocessing["tfidf_vectorizer"]
        self.scaler = preprocessing["scaler"]

        if preprocessing["embedding_size"] != self.embedding_size:
            raise ValueError("Word2Vec embedding size mismatch.")

        # C6 neural network
        checkpoint = torch.load(
            C6_DIR / "job_matching_nn.pth",
            map_location="cpu",
            weights_only=False
        )

        self.classifier = JobMatchingNN(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            dropout=checkpoint["dropout"]
        )

        if checkpoint["embedding_size"] != self.embedding_size:
            raise ValueError("Checkpoint embedding size mismatch.")

        self.classifier.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.classifier.eval()

        print("Models loaded successfully.")
        print("Candidates available:", len(self.cvs))
        print("Word2Vec dimensions:", self.embedding_size)
        print("Classifier input features:", checkpoint["input_size"])


    # --------------------------------------------------
    # 4. WORD2VEC DOCUMENT REPRESENTATION
    # --------------------------------------------------

    def tokenize(self, text):
        return str(text).lower().split()


    def document_vector(self, text):

        tokens = self.tokenize(text)

        valid_tokens = [
            token for token in tokens
            if token in self.word2vec.wv
        ]

        if not valid_tokens:
            return np.zeros(
                self.embedding_size,
                dtype=np.float32
            )

        vectors = np.array([
            self.word2vec.wv[token]
            for token in valid_tokens
        ], dtype=np.float32)

        return vectors.mean(axis=0)


    def cosine_similarity(self, a, b):

        denominator = (
            np.linalg.norm(a) * np.linalg.norm(b)
        )

        if denominator == 0:
            return 0.0

        return float(np.dot(a, b) / denominator)


    # --------------------------------------------------
    # 5. C6 FEATURE ENGINEERING
    # Must match train_nn.py and test_nn.py
    # --------------------------------------------------

    def create_classifier_features(
        self,
        cv_texts,
        job_description,
        skill_scores
    ):

        cv_matrix = self.vectorizer.transform(cv_texts)

        jd_matrix = self.vectorizer.transform(
            [job_description] * len(cv_texts)
        )

        # TF-IDF pair features
        difference = abs(cv_matrix - jd_matrix)

        similarity_features = cv_matrix.multiply(
            jd_matrix
        )

        # Word2Vec embeddings
        cv_embeddings = np.vstack([
            self.document_vector(text)
            for text in cv_texts
        ])

        jd_vector = self.document_vector(job_description)

        jd_embeddings = np.tile(
            jd_vector,
            (len(cv_texts), 1)
        )

        embedding_product = (
            cv_embeddings * jd_embeddings
        )

        embedding_difference = np.abs(
            cv_embeddings - jd_embeddings
        )

        # Word2Vec cosine similarity
        embedding_similarity = np.array([
            self.cosine_similarity(cv_vector, jd_vector)
            for cv_vector in cv_embeddings
        ]).reshape(-1, 1)

        # TF-IDF engineered features
        text_similarity = np.asarray(
            similarity_features.sum(axis=1)
        ).reshape(-1, 1)

        text_difference = np.asarray(
            difference.sum(axis=1)
        ).reshape(-1, 1)

        # Same numeric feature order as training
        numeric_features = np.column_stack([
            np.asarray(skill_scores),
            text_similarity.ravel(),
            text_difference.ravel(),
            embedding_similarity.ravel()
        ])

        numeric_features = self.scaler.transform(
            numeric_features
        )

        # Same feature order as training
        combined = hstack([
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

        return combined.toarray().astype(np.float32)


    # --------------------------------------------------
    # 6. RANK CANDIDATES
    # --------------------------------------------------

    def rank_candidates(self, job_description, top_k=10):

        if not isinstance(job_description, str):
            raise TypeError("Job description must be text.")

        if not job_description.strip():
            raise ValueError("Job description cannot be empty.")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        cv_texts = self.cvs["cv_text"].tolist()

        semantic_scores = []
        skill_scores = []
        matched_skills = []
        missing_skills = []

        jd_vector = self.document_vector(job_description)

        # Calculate ranking features
        for cv_text in cv_texts:

            cv_vector = self.document_vector(cv_text)

            semantic = self.cosine_similarity(
                cv_vector,
                jd_vector
            )

            skill_result = calculate_skill_match(
                cv_text,
                job_description
            )

            semantic_scores.append(semantic)

            skill_scores.append(
                float(skill_result["match_score"]) / 100.0
            )

            matched_skills.append(
                ", ".join(skill_result["matched_skills"])
            )

            missing_skills.append(
                ", ".join(skill_result["missing_skills"])
            )

        # C4 hybrid ranking score
        hybrid_scores = (
            self.semantic_weight * np.array(semantic_scores)
            + self.skill_weight * np.array(skill_scores)
        )

        # C6 neural-network classifier
        features = self.create_classifier_features(
            cv_texts,
            job_description,
            skill_scores
        )

        with torch.no_grad():

            feature_tensor = torch.tensor(
                features,
                dtype=torch.float32
            )

            logits = self.classifier(feature_tensor)

            classifier_scores = torch.sigmoid(
                logits
            ).numpy().ravel()

        # Assemble ranking results
        results = self.cvs[
            ["candidate_id", "job_family", "experience_years"]
        ].copy()

        results["semantic_similarity"] = semantic_scores
        results["skill_match_score"] = skill_scores
        results["hybrid_ranking_score"] = hybrid_scores

        # This is a classifier score, not a calibrated probability
        results["classifier_score"] = classifier_scores

        results["matched_skills"] = matched_skills
        results["missing_skills"] = missing_skills

        results = results.sort_values(
            "hybrid_ranking_score",
            ascending=False,
            kind="mergesort"
        ).reset_index(drop=True)

        results.insert(
            0,
            "rank",
            np.arange(1, len(results) + 1)
        )

        results["semantic_similarity"] *= 100
        results["skill_match_score"] *= 100
        results["hybrid_ranking_score"] *= 100
        results["classifier_score"] *= 100

        return results.head(min(top_k, len(results)))
