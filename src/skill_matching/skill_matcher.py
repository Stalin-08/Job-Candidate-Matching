
import re
import difflib
import pandas as pd
from pathlib import Path
from itertools import combinations


# ---------------------------------------------------------
# 1. CANONICAL SKILL LEXICON AND ALIASES
# ---------------------------------------------------------

SKILL_ALIASES = {
    "Python": ["python", "python3", "py"],
    "SQL": ["sql", "structured query language"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Machine Learning": ["machine learning", "ml"],
    "Statistics": ["statistics", "statistical analysis"],
    "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "Data Visualization": ["data visualization", "data viz"],
    "Matplotlib": ["matplotlib"],
    "Deep Learning": ["deep learning"],
    "Apache Spark": ["apache spark", "spark", "pyspark"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "ETL": ["etl", "extract transform load"],
    "Data Warehousing": ["data warehousing", "data warehouse"],
    "AWS": ["aws", "amazon web services"],
    "Docker": ["docker"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "C++": ["c++", "cpp"],
    "Git": ["git", "version control"],
    "REST API": ["rest api", "restful api", "rest"],
    "Algorithms": ["algorithms", "algorithm design"],
    "Data Structures": ["data structures"],
    "Testing": ["testing", "software testing", "unit testing"],
    "System Design": ["system design"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch"],
    "MLOps": ["mlops", "machine learning operations"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Model Deployment": ["model deployment", "model serving"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "React": ["react", "reactjs"],
    "Node.js": ["node.js", "nodejs"],
    "MongoDB": ["mongodb", "mongo db"],
    "TypeScript": ["typescript", "ts"],
    "Network Security": ["network security"],
    "Linux": ["linux"],
    "Wireshark": ["wireshark"],
    "Penetration Testing": ["penetration testing", "pentesting"],
    "Firewalls": ["firewall", "firewalls"],
    "Cryptography": ["cryptography"],
    "SIEM": ["siem", "security information and event management"],
    "Incident Response": ["incident response"],
    "Ethical Hacking": ["ethical hacking"]
}


# Build reverse alias lookup.
ALIAS_TO_SKILL = {}

for canonical_skill, aliases in SKILL_ALIASES.items():
    for alias in aliases:
        ALIAS_TO_SKILL[alias.lower()] = canonical_skill


# ---------------------------------------------------------
# 2. TEXT NORMALIZATION
# ---------------------------------------------------------

def normalize_text(text):
    """Normalize text without removing technical characters."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------
# 3. SIMILARITY MEASURE 1: SEQUENCE MATCHER
# ---------------------------------------------------------

def levenshtein_style_similarity(text1, text2):
    """
    SequenceMatcher ratio: a normalized edit-sequence
    similarity measure, similar in purpose to edit distance.

    Note: This is not the exact Levenshtein algorithm.
    """
    text1 = normalize_text(text1)
    text2 = normalize_text(text2)

    return difflib.SequenceMatcher(
        None, text1, text2
    ).ratio()


# ---------------------------------------------------------
# 4. SIMILARITY MEASURE 2: CHARACTER TRIGRAM JACCARD
# ---------------------------------------------------------

def character_ngrams(text, n=3):
    text = normalize_text(text)

    if len(text) < n:
        return {text} if text else set()

    return {
        text[i:i + n]
        for i in range(len(text) - n + 1)
    }


def trigram_jaccard_similarity(text1, text2):
    """Calculate Jaccard similarity using character trigrams."""
    set1 = character_ngrams(text1)
    set2 = character_ngrams(text2)

    if not set1 and not set2:
        return 1.0

    if not set1 or not set2:
        return 0.0

    return len(set1.intersection(set2)) / len(set1.union(set2))


# ---------------------------------------------------------
# 5. CANONICAL ALIAS MATCHING
# ---------------------------------------------------------

def extract_skills(text):
    """
    Extract canonical skills using aliases and word boundaries.

    Longer aliases are checked first to reduce partial-match
    problems, such as Java versus JavaScript.
    """
    text = normalize_text(text)
    found_skills = set()

    sorted_aliases = sorted(
        ALIAS_TO_SKILL.keys(),
        key=len,
        reverse=True
    )

    for alias in sorted_aliases:
        pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.add(ALIAS_TO_SKILL[alias])

    return sorted(found_skills)


# ---------------------------------------------------------
# 6. FUZZY SKILL MATCHING
# ---------------------------------------------------------

def fuzzy_canonical_match(skill_text, threshold=0.82):
    """
    Compare an unknown skill phrase against known aliases
    using both similarity methods.

    Returns the best canonical match only if the threshold
    is reached. Exact aliases are handled separately.
    """
    candidate = normalize_text(skill_text)

    if candidate in ALIAS_TO_SKILL:
        return ALIAS_TO_SKILL[candidate]

    best_skill = None
    best_score = 0.0

    for alias, canonical_skill in ALIAS_TO_SKILL.items():
        sequence_score = levenshtein_style_similarity(
            candidate, alias
        )
        trigram_score = trigram_jaccard_similarity(
            candidate, alias
        )

        combined_score = (
            0.5 * sequence_score +
            0.5 * trigram_score
        )

        if combined_score > best_score:
            best_score = combined_score
            best_skill = canonical_skill

    if best_score >= threshold:
        return best_skill

    return None


# ---------------------------------------------------------
# 7. CV-JD SKILL MATCHING
# ---------------------------------------------------------

def calculate_skill_match(cv_text, job_description):
    """
    Compare CV skills with JD skills.

    The output format retains the original match_score,
    matched_skills and missing_skills fields for compatibility.
    """
    candidate_skills = set(extract_skills(cv_text))
    required_skills = set(extract_skills(job_description))

    if not required_skills:
        return {
            "candidate_skills": sorted(candidate_skills),
            "required_skills": [],
            "matched_skills": [],
            "missing_skills": [],
            "match_score": 0.0
        }

    matched_skills = candidate_skills.intersection(
        required_skills
    )

    missing_skills = required_skills - candidate_skills

    score = (
        len(matched_skills) / len(required_skills)
    ) * 100

    return {
        "candidate_skills": sorted(candidate_skills),
        "required_skills": sorted(required_skills),
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "match_score": round(score, 2)
    }


# ---------------------------------------------------------
# 8. RUN MATCHING ON TEST DATA
# ---------------------------------------------------------

if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    input_path = (
        project_root / "data" / "processed" / "test.csv"
    )

    output_path = (
        project_root / "data" / "processed"
        / "skill_matching_results.csv"
    )

    df = pd.read_csv(input_path)

    results = []

    for _, row in df.iterrows():

        match = calculate_skill_match(
            row["cv_text"],
            row["job_description"]
        )

        results.append({
            "candidate_id": row["candidate_id"],
            "job_id": row["job_id"],
            "relevance_label": row["relevance_label"],
            "match_score": match["match_score"],
            "candidate_skills": ", ".join(
                match["candidate_skills"]
            ),
            "matched_skills": ", ".join(
                match["matched_skills"]
            ),
            "missing_skills": ", ".join(
                match["missing_skills"]
            )
        })

    output = pd.DataFrame(results)
    output.to_csv(output_path, index=False)

    print("SKILL MATCHING COMPLETED")
    print("-" * 50)
    print("Total pairs:", len(output))
    print(
        "Average skill match:",
        round(output["match_score"].mean(), 2), "%"
    )
    print("\nSample results:")
    print(output.head(10).to_string(index=False))
    print("\nSaved:", output_path)
