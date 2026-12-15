
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/synthetic")

cvs = pd.read_csv(DATA_DIR / "cvs.csv")
jobs = pd.read_csv(DATA_DIR / "job_descriptions.csv")
feedback = pd.read_csv(DATA_DIR / "candidate_feedback.csv")


def inspect_dataset(name, df):
    print(f"\n{'=' * 50}")
    print(f"{name.upper()} DATASET")
    print("=" * 50)

    print("\nShape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())


inspect_dataset("CV", cvs)
inspect_dataset("Job Description", jobs)
inspect_dataset("Feedback", feedback)

print("\n\nCV TEXT LENGTH STATISTICS")
print(cvs["cv_text"].astype(str).str.len().describe())

print("\n\nCV DISTRIBUTION BY JOB FAMILY")
print(cvs["job_family"].value_counts())

print("\n\nAVERAGE EXPERIENCE BY JOB FAMILY")
print(cvs.groupby("job_family")["experience_years"].mean().round(2))

print("\n\nFEEDBACK SENTIMENT DISTRIBUTION")
print(feedback["sentiment"].value_counts())

print("\n\nSAMPLE CV")
print(cvs["cv_text"].iloc[0])

print("\n\nSAMPLE JOB DESCRIPTION")
print(jobs["job_description"].iloc[0])

print("\n\nSAMPLE FEEDBACK")
print(feedback["feedback_text"].iloc[0])

print("\n\nDATASET INSPECTION COMPLETED")
