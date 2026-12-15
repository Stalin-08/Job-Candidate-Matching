
"""
C1: Synthetic recruitment dataset generator
Project: Job-Candidate Matching Engine
Random seed: 42
"""

import random
import pandas as pd
from pathlib import Path

SEED = 42
random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Six job families and their associated skills
JOB_FAMILIES = {
    "Data Science": [
        "Python", "SQL", "Pandas", "NumPy", "Machine Learning",
        "Statistics", "Scikit-learn", "Data Visualization",
        "Matplotlib", "Deep Learning"
    ],
    "Data Engineering": [
        "Python", "SQL", "Apache Spark", "Kafka", "Airflow",
        "ETL", "Data Warehousing", "AWS", "Docker", "PostgreSQL"
    ],
    "Software Engineering": [
        "Python", "Java", "C++", "Git", "REST API",
        "Algorithms", "Data Structures", "Docker",
        "Testing", "System Design"
    ],
    "Machine Learning Engineering": [
        "Python", "TensorFlow", "PyTorch", "Scikit-learn",
        "Deep Learning", "MLOps", "Docker", "Kubernetes",
        "Model Deployment", "Machine Learning"
    ],
    "Web Development": [
        "HTML", "CSS", "JavaScript", "React", "Node.js",
        "REST API", "MongoDB", "SQL", "Git", "TypeScript"
    ],
    "Cybersecurity": [
        "Network Security", "Linux", "Python", "Wireshark",
        "Penetration Testing", "Firewalls", "Cryptography",
        "SIEM", "Incident Response", "Ethical Hacking"
    ]
}

EDUCATION = [
    "Bachelor of Computer Science",
    "Bachelor of Information Technology",
    "Master of Data Science",
    "Bachelor of Software Engineering"
]

EXPERIENCE = [
    "Completed an academic project involving practical implementation.",
    "Worked on technical assignments and collaborative projects.",
    "Developed solutions using industry-relevant technologies.",
    "Performed analysis, testing and documentation of projects.",
    "Built applications and improved technical problem-solving skills."
]

# Generate synthetic CVs
def generate_cvs(per_family=100):

    records = []
    candidate_id = 1

    for family, skills in JOB_FAMILIES.items():

        for _ in range(per_family):

            selected_skills = random.sample(
                skills,
                k=random.randint(5, len(skills))
            )

            extra_skills = random.sample(
                ["Git", "Communication", "Problem Solving",
                 "Teamwork", "Linux"],
                k=2
            )

            education = random.choice(EDUCATION)
            experience = random.choice(EXPERIENCE)
            years = random.randint(0, 8)

            cv_text = (
                f"{education}. "
                f"Interested in {family}. "
                f"Skills include {', '.join(selected_skills)}. "
                f"Additional skills include {', '.join(extra_skills)}. "
                f"{experience} "
                f"Experience level: {years} years."
            )

            records.append({
                "candidate_id": f"CAND_{candidate_id:04d}",
                "job_family": family,
                "skills": ", ".join(selected_skills + extra_skills),
                "education": education,
                "experience_years": years,
                "experience_description": experience,
                "cv_text": cv_text
            })

            candidate_id += 1

    return pd.DataFrame(records)


# Generate synthetic job descriptions
def generate_jobs():

    descriptions = {
        "Data Science":
            "We seek a Data Scientist skilled in Python, SQL, "
            "statistics, machine learning, Pandas, NumPy and "
            "data visualization. Responsibilities include data "
            "analysis, predictive modelling and communicating insights.",

        "Data Engineering":
            "We seek a Data Engineer with Python, SQL, Apache Spark, "
            "Kafka, Airflow and ETL experience. Responsibilities include "
            "building scalable pipelines and managing data warehouses.",

        "Software Engineering":
            "We seek a Software Engineer skilled in Java, Python, C++, "
            "algorithms, data structures, Git and REST APIs. "
            "Responsibilities include developing and testing software.",

        "Machine Learning Engineering":
            "We seek an ML Engineer with Python, TensorFlow, PyTorch, "
            "MLOps and Docker experience. Responsibilities include "
            "training, deploying and monitoring machine learning models.",

        "Web Development":
            "We seek a Web Developer skilled in HTML, CSS, JavaScript, "
            "React, Node.js, TypeScript and REST APIs. Responsibilities "
            "include developing and maintaining web applications.",

        "Cybersecurity":
            "We seek a Cybersecurity Analyst skilled in Linux, network "
            "security, Wireshark, penetration testing, SIEM and "
            "incident response. Responsibilities include identifying "
            "security risks and protecting information systems."
    }

    return pd.DataFrame([
        {
            "job_id": f"JOB_{i:03d}",
            "job_family": family,
            "job_title": family,
            "job_description": description
        }
        for i, (family, description) in enumerate(
            descriptions.items(), start=1
        )
    ])


# Generate synthetic feedback texts
def generate_feedback(count=400):

    positive = [
        "The application process was smooth and professional.",
        "The recruiter communicated clearly throughout the process.",
        "I received helpful feedback after my interview.",
        "The hiring team was friendly and supportive.",
        "The experience was excellent and well organised."
    ]

    negative = [
        "I never received an update about my application.",
        "The recruiter was unprofessional and unresponsive.",
        "The interview process was confusing and frustrating.",
        "I received no feedback despite repeated follow-ups.",
        "The application experience was disappointing."
    ]

    neutral = [
        "I submitted my application and completed the interview.",
        "The recruiter explained the next steps.",
        "I am waiting for the recruitment team's response.",
        "The interview was scheduled for next week.",
        "My application is currently under review."
    ]

    records = []

    for i in range(count):

        sentiment = random.choice(["positive", "negative", "neutral"])

        if sentiment == "positive":
            text = random.choice(positive)
        elif sentiment == "negative":
            text = random.choice(negative)
        else:
            text = random.choice(neutral)

        records.append({
            "feedback_id": f"FB_{i+1:04d}",
            "feedback_text": text,
            "sentiment": sentiment,
            "sentiment_label": {
                "negative": 0,
                "neutral": 1,
                "positive": 2
            }[sentiment]
        })

    return pd.DataFrame(records)


# Main execution
if __name__ == "__main__":

    cvs = generate_cvs(100)
    jobs = generate_jobs()
    feedback = generate_feedback(400)

    (DATA_DIR / "synthetic").mkdir(parents=True, exist_ok=True)

    cvs.to_csv(
        DATA_DIR / "synthetic" / "cvs.csv",
        index=False
    )

    jobs.to_csv(
        DATA_DIR / "synthetic" / "job_descriptions.csv",
        index=False
    )

    feedback.to_csv(
        DATA_DIR / "synthetic" / "candidate_feedback.csv",
        index=False
    )

    print("\nDATASET GENERATION COMPLETED")
    print("-" * 40)

    print(f"Total CVs: {len(cvs)}")
    print(f"Job families: {cvs['job_family'].nunique()}")
    print(f"Job descriptions: {len(jobs)}")
    print(f"Feedback records: {len(feedback)}")

    print("\nCV distribution:")
    print(cvs["job_family"].value_counts())

    print("\nFeedback distribution:")
    print(feedback["sentiment"].value_counts())

    print("\nFiles saved successfully!")
