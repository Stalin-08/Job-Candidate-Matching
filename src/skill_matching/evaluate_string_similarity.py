
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from skill_matching.skill_matcher import (
    levenshtein_style_similarity,
    trigram_jaccard_similarity
)


# ---------------------------------------------------------
# 100 CURATED, MANUALLY LABELLED SKILL PAIRS
# 1 = same skill; 0 = different skills
# ---------------------------------------------------------

positive_pairs = [
    ("Python", "Python3"),
    ("Python", "Py"),
    ("Scikit-learn", "sklearn"),
    ("Scikit-learn", "scikit learn"),
    ("JavaScript", "Javascript"),
    ("Node.js", "Nodejs"),
    ("PostgreSQL", "Postgres"),
    ("Apache Spark", "PySpark"),
    ("Apache Kafka", "Kafka"),
    ("Kubernetes", "K8s"),
    ("AWS", "Amazon Web Services"),
    ("REST API", "RESTful API"),
    ("C++", "cpp"),
    ("TensorFlow", "tensorflow"),
    ("PyTorch", "pytorch"),
    ("NumPy", "numpy"),
    ("Pandas", "pandas"),
    ("Machine Learning", "machine learning"),
    ("Deep Learning", "deep learning"),
    ("Data Visualization", "data visualization"),
    ("Penetration Testing", "pentesting"),
    ("Firewalls", "firewall"),
    ("MongoDB", "Mongo DB"),
    ("HTML", "HTML5"),
    ("CSS", "CSS3"),
    ("TypeScript", "typescript"),
    ("ETL", "Extract Transform Load"),
    ("Airflow", "Apache Airflow"),
    ("SIEM", "Security Information and Event Management"),
    ("MLOps", "Machine Learning Operations"),
    ("Incident Response", "incident response"),
    ("System Design", "system design"),
    ("Data Structures", "data structures"),
    ("Data Warehousing", "data warehouse"),
    ("Statistics", "statistical analysis"),
    ("Model Deployment", "model serving"),
    ("Git", "version control"),
    ("Wireshark", "wireshark"),
    ("Linux", "linux"),
    ("Cryptography", "cryptography"),
    ("React", "ReactJS"),
    ("Java", "java"),
    ("SQL", "Structured Query Language"),
    ("Algorithms", "algorithm design"),
    ("Matplotlib", "matplotlib"),
    ("Network Security", "network security"),
    ("Testing", "software testing"),
    ("Docker", "docker"),
    ("MySQL", "mysql"),
    ("REST API", "rest api")
]

negative_pairs = [
    ("Java", "JavaScript"),
    ("SQL", "MySQL"),
    ("Python", "PyTorch"),
    ("Pandas", "NumPy"),
    ("TensorFlow", "PyTorch"),
    ("HTML", "CSS"),
    ("React", "Node.js"),
    ("AWS", "Azure"),
    ("Docker", "Kubernetes"),
    ("Kafka", "Airflow"),
    ("Linux", "Windows"),
    ("Git", "GitHub"),
    ("MongoDB", "PostgreSQL"),
    ("C++", "C#"),
    ("Machine Learning", "Deep Learning"),
    ("Data Science", "Data Engineering"),
    ("REST API", "GraphQL"),
    ("Matplotlib", "Seaborn"),
    ("Statistics", "Mathematics"),
    ("Cybersecurity", "Software Engineering"),
    ("ETL", "ELT"),
    ("Java", "Java EE"),
    ("SQL", "NoSQL"),
    ("Python", "Jython"),
    ("Spark", "Sparkling"),
    ("Node.js", "Next.js"),
    ("React", "Angular"),
    ("CSS", "SCSS"),
    ("AWS", "GCP"),
    ("MySQL", "PostgreSQL"),
    ("Kubernetes", "Docker"),
    ("Pandas", "Spark"),
    ("NumPy", "SciPy"),
    ("PyTorch", "Python"),
    ("Kafka", "RabbitMQ"),
    ("Airflow", "Prefect"),
    ("Linux", "Unix"),
    ("Wireshark", "Nmap"),
    ("SIEM", "SOAR"),
    ("Firewall", "VPN"),
    ("Cryptography", "Cybersecurity"),
    ("C++", "Java"),
    ("TypeScript", "JavaScript"),
    ("HTML", "XML"),
    ("Data Warehouse", "Data Lake"),
    ("MLOps", "DevOps"),
    ("Model Deployment", "Model Training"),
    ("Penetration Testing", "Incident Response"),
    ("REST", "RESTful unrelated"),
    ("Postgres", "Progress")
]

assert len(positive_pairs) == 50
assert len(negative_pairs) == 50

labelled_pairs = (
    [(a, b, 1) for a, b in positive_pairs] +
    [(a, b, 0) for a, b in negative_pairs]
)

df = pd.DataFrame(
    labelled_pairs,
    columns=["skill_a", "skill_b", "actual_label"]
)


# ---------------------------------------------------------
# CALCULATE BOTH SIMILARITY SCORES
# ---------------------------------------------------------

df["sequence_similarity"] = df.apply(
    lambda row: levenshtein_style_similarity(
        row["skill_a"], row["skill_b"]
    ),
    axis=1
)

df["trigram_jaccard"] = df.apply(
    lambda row: trigram_jaccard_similarity(
        row["skill_a"], row["skill_b"]
    ),
    axis=1
)


# Thresholds are experimental starting points.
# Tune on a separate development set for a final study.
SEQUENCE_THRESHOLD = 0.75
TRIGRAM_THRESHOLD = 0.50

df["sequence_prediction"] = (
    df["sequence_similarity"] >= SEQUENCE_THRESHOLD
).astype(int)

df["trigram_prediction"] = (
    df["trigram_jaccard"] >= TRIGRAM_THRESHOLD
).astype(int)


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluate_model(y_true, y_pred, model_name):

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    matrix = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    print(f"\n{model_name}")
    print("-" * 45)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix:")
    print(matrix)

    return {
        "method": model_name,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }


print("=" * 55)
print("C3 STRING SIMILARITY EVALUATION")
print("=" * 55)

print("Total labelled pairs:", len(df))
print("Positive pairs:", int(df["actual_label"].sum()))
print("Negative pairs:", int((df["actual_label"] == 0).sum()))

results = []

results.append(
    evaluate_model(
        df["actual_label"],
        df["sequence_prediction"],
        "SequenceMatcher"
    )
)

results.append(
    evaluate_model(
        df["actual_label"],
        df["trigram_prediction"],
        "Character Trigram Jaccard"
    )
)


# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

output_dir = PROJECT_ROOT / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_dir / "skill_similarity_100_pairs.csv",
    index=False
)

pd.DataFrame(results).to_csv(
    output_dir / "skill_similarity_metrics.csv",
    index=False
)

print("\nSaved evaluation files:")
print("- skill_similarity_100_pairs.csv")
print("- skill_similarity_metrics.csv")


# ---------------------------------------------------------
# SHOW EXAMPLES OF POSSIBLE ERRORS
# ---------------------------------------------------------

print("\nSequenceMatcher false positives:")
print(
    df[
        (df["actual_label"] == 0) &
        (df["sequence_prediction"] == 1)
    ][["skill_a", "skill_b", "sequence_similarity"]]
    .to_string(index=False)
)

print("\nTrigram Jaccard false positives:")
print(
    df[
        (df["actual_label"] == 0) &
        (df["trigram_prediction"] == 1)
    ][["skill_a", "skill_b", "trigram_jaccard"]]
    .to_string(index=False)
)
