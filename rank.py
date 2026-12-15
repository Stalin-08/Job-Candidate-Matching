
from src.models.inference import JobCandidateMatcher


def main():

    print("=" * 65)
    print("JOB–CANDIDATE MATCHING ENGINE")
    print("=" * 65)

    matcher = JobCandidateMatcher()

    print("\nEnter the job description.")
    print("Type END on a new line when finished.\n")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        lines.append(line)

    job_description = "\n".join(lines)

    if not job_description.strip():
        print("Error: Job description cannot be empty.")
        return

    top_k_input = input(
        "\nHow many candidates should be shortlisted? (default 10): "
    ).strip()

    top_k = int(top_k_input) if top_k_input else 10

    if top_k < 1:
        print("Please enter a number greater than zero.")
        return

    print("\nRanking candidates...")

    results = matcher.rank_candidates(
        job_description,
        top_k=top_k
    )

    print("\n" + "=" * 65)
    print("RANKED CANDIDATE SHORTLIST")
    print("=" * 65)

    display_columns = [
        "rank",
        "candidate_id",
        "job_family",
        "semantic_similarity",
        "skill_match_score",
        "hybrid_ranking_score",
        "classifier_score"
    ]

    print(
        results[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("CANDIDATE SKILL EXPLANATIONS")
    print("=" * 65)

    for _, row in results.iterrows():

        print(f"\nRank {row['rank']} — {row['candidate_id']}")

        print(
            "Matched skills:",
            row["matched_skills"] or "None"
        )

        print(
            "Missing skills:",
            row["missing_skills"] or "None"
        )

    output_file = "ranked_candidates.csv"

    results.to_csv(output_file, index=False)

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
