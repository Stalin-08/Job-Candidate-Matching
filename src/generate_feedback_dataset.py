
import random
import pandas as pd
from pathlib import Path

SEED = 42
random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "synthetic" / "candidate_feedback.csv"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Multiple independently varied sentence components
DATA = {
    "negative": {
        "open": [
            "I was disappointed because",
            "Unfortunately",
            "My experience was frustrating because",
            "I had a poor experience when",
            "The recruitment process was difficult because",
            "I felt ignored after",
            "I was unhappy that",
            "The hiring experience suffered because"
        ],
        "problem": [
            "the recruiter never answered my questions",
            "my application received no useful feedback",
            "the interview was cancelled without notice",
            "the company repeatedly changed the schedule",
            "I received conflicting information about the role",
            "my follow-up messages went unanswered",
            "the hiring team failed to explain its decision",
            "the promised update never arrived",
            "the recruiter communicated very poorly",
            "the application process lacked transparency",
            "I was left waiting without an explanation",
            "the interviewers appeared unprepared",
            "the company did not respect the agreed timeline",
            "I could not get clarification about the position"
        ],
        "end": [
            "and this affected my confidence in the company",
            "which made the process stressful",
            "and I could not understand the next steps",
            "which wasted my time",
            "and the experience felt unprofessional",
            "so I would not recommend the process",
            "and I expected better communication",
            "which made the experience disappointing"
        ]
    },
    "neutral": {
        "open": [
            "My application is currently",
            "I recently",
            "The recruiter informed me that",
            "At this stage",
            "The interview process",
            "I am still",
            "The hiring team",
            "As part of the recruitment process"
        ],
        "problem": [
            "waiting for a response after the interview",
            "under review by the recruitment team",
            "scheduled an initial screening call",
            "requested additional documents from me",
            "confirmed receipt of my application",
            "provided information about the role",
            "has not announced a final decision",
            "included a technical interview",
            "asked about my previous experience",
            "shared the expected recruitment timeline",
            "is waiting for feedback from the interviewer",
            "involves an online assessment",
            "has moved to the next interview stage",
            "requires further review of my CV"
        ],
        "end": [
            "and I am waiting for further information",
            "according to the information I received",
            "with no final decision available yet",
            "and the next step is pending",
            "as communicated by the recruiter",
            "and I will wait for an update",
            "without any confirmed outcome",
            "based on the current application status"
        ]
    },
    "positive": {
        "open": [
            "I appreciated that",
            "My experience was positive because",
            "The recruiter impressed me when",
            "I was pleased that",
            "The hiring team did well because",
            "I felt welcomed when",
            "The interview was enjoyable because",
            "I would recommend the process because"
        ],
        "problem": [
            "the recruiter answered all my questions clearly",
            "the company provided timely updates",
            "the interviewers were friendly and professional",
            "I received constructive feedback",
            "the hiring team explained the role in detail",
            "the interview was well organized",
            "communication remained consistent throughout",
            "the recruiter respected my time",
            "the application process was straightforward",
            "the team provided helpful guidance",
            "the interviewers showed genuine interest",
            "I understood every stage of the process",
            "the recruiter responded quickly to my messages",
            "the company communicated its expectations clearly"
        ],
        "end": [
            "and I felt confident throughout the process",
            "which made the experience enjoyable",
            "and I would gladly apply again",
            "which showed professionalism",
            "and I felt respected as an applicant",
            "so I have a positive impression of the company",
            "and the process felt transparent",
            "which made everything easier"
        ]
    }
}

COUNTS = {
    "negative": 140,
    "neutral": 135,
    "positive": 125
}

records = []

for sentiment, count in COUNTS.items():
    components = DATA[sentiment]
    combinations = set()

    # Each sentence uses three independently selected components.
    while len(combinations) < count:
        sentence = (
            random.choice(components["open"]) + " "
            + random.choice(components["problem"]) + " "
            + random.choice(components["end"]) + "."
        )
        combinations.add(sentence)

    for sentence in combinations:
        records.append({
            "feedback_text": sentence,
            "sentiment": sentiment,
            "sentiment_label": {
                "negative": 0,
                "neutral": 1,
                "positive": 2
            }[sentiment]
        })

random.shuffle(records)

df = pd.DataFrame(records)
df.insert(
    0,
    "feedback_id",
    [f"FB_{i:04d}" for i in range(1, len(df) + 1)]
)

df.to_csv(OUTPUT, index=False)

print("Dataset generated successfully.")
print("Total records:", len(df))
print("Unique feedback:", df.feedback_text.nunique())
print("Duplicates:", df.feedback_text.duplicated().sum())
print("\nSentiment distribution:")
print(df.sentiment.value_counts())
print("\nSample:")
print(df.head(10).to_string(index=False))
