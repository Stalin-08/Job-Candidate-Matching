# Decision Log — Job–Candidate Matching Engine

This document records the main decisions, experiments and changes made during the project. Dates reflect the project work recorded in the project notes.

## 2026-12-15 — Dataset and experimental design
- Generated a synthetic corpus rather than using real CVs, to avoid personal information.
- Used 600 CVs across six job families, six job descriptions and 400 feedback texts.
- Expanded the six job descriptions to 200–400 words (final range: 229–253 words).
- Created 3,600 CV–JD pairs. Relevance was defined by matching job family. This was retained as a proxy label and documented as a limitation.
- Split pairs by candidate (420 train, 90 validation, 90 test candidates) with seed 42 to avoid candidate overlap between splits.

## 2026-12-15 — Preprocessing
- Lowercased, tokenized, normalized and lemmatized the text.
- Kept structured skills, education and experience fields separate from free text.
- Recorded corpus statistics: 20,492 tokens and 472 vocabulary terms.
- Observed that repeated synthetic templates reduced vocabulary diversity.

## 2026-12-15 — Text representations (C2)
- Established TF-IDF as the baseline.
- Trained Word2Vec locally rather than relying on pretrained embeddings.
- Compared CBOW and Skip-gram, 50 and 100 dimensions, windows 3 and 5, and mean versus TF-IDF-weighted mean pooling.
- Selected Skip-gram, 50 dimensions, window 5 and weighted pooling as the best C2 validation configuration (ROC-AUC 0.9934, average precision 0.9702).
- Nearest-neighbour inspection showed generic template-related terms around “python”; this was recorded as a corpus-quality limitation.
- Out-of-vocabulary tokens were skipped; an all-OOV document receives a zero vector.

## 2026-12-15 — Skill matching (C3)
- Created a canonical skill lexicon with common aliases, including Py/Python3/Python and sklearn/scikit-learn.
- Kept Java and JavaScript as separate skills to avoid a known ambiguity.
- Compared SequenceMatcher and character-trigram Jaccard on 100 manually labelled pairs.
- SequenceMatcher had higher recall; trigram Jaccard had higher precision.
- Recorded false-positive examples such as SQL/MySQL, SQL/NoSQL and Python/Jython.
- Kept the final CV–JD score based on canonical skill and alias overlap rather than treating fuzzy string similarity as definitive proof of a skill.

## 2026-12-15 — Ranking (C4)
- Compared TF-IDF, Word2Vec mean pooling, Word2Vec weighted pooling and hybrid ranking.
- Selected a hybrid weighting of 0.8 semantic similarity and 0.2 skill match using validation MAP.
- Held-out test results showed hybrid Word2Vec + skills with MAP 0.9500 and NDCG@10 0.9653.
- Inspected the top-10 results for Data Science and Data Engineering. The inspected top-10 lists had no proxy-label false positives; relevant candidates still appeared below the cutoff.

## 2026-12-15 — Custom SVM (C5)
- Implemented hinge loss with L2 regularization and mini-batch subgradient descent from scratch.
- Tuned learning rate, regularization and epochs using validation data.
- Selected learning rate 0.01, lambda 0.01, batch size 32 and 200 epochs for the final test run.
- Compared against sklearn LinearSVC as a benchmark, while keeping the custom implementation as the required core model.
- Final custom-SVM test macro-F1: 0.9572.

## 2026-12-15 — Neural network revision (C6)
- The first network version did not include the required Word2Vec document-embedding features.
- Backed up the earlier training and inference scripts before changing the implementation.
- Updated the network to combine TF-IDF pair features, Word2Vec document embeddings, skill score and engineered similarity features.
- Final input width: 9,260 features; architecture: 128-unit hidden layer, ReLU and dropout 0.2.
- Training used early stopping; best validation loss was at epoch 49. The recorded training run took about 61.9 seconds.
- Validation and test metrics were all 1.0. This unusually high result was documented with a clear warning about synthetic templates and proxy labels.

## 2026-12-15 — Sentiment analysis (C7)
- Replaced an initially repetitive feedback corpus with 400 unique generated feedback texts.
- Used a stratified 70/15/15 split and checked that duplicates did not cross splits.
- Compared SVM and neural network with TF-IDF and Word2Vec.
- All four configurations achieved macro-F1 1.0 on the small held-out test set.
- Documented that repeated sentiment phrase patterns may make the result optimistic; negation was preserved but not separately stress-tested.

## 2026-12-15 — Integration (C8)
- Updated inference to use the revised C6 feature construction and trained artifacts.
- Confirmed that `rank.py` loaded the models and produced a ranked shortlist for a Junior Data Scientist job description.
- Displayed semantic similarity, skill-match score, hybrid score, classifier score and matched/missing skills.
- Used the label `classifier_score`, not calibrated probability, because calibration was not evaluated.

## 2026-12-15 — Reporting and repository preparation (C9)
- Prepared a report and this separate decision log.
- The report describes the proxy-label assumption, synthetic-data limitations and the actual recorded test metrics.
- Keep the final report and decision log in `reports/` so they are tracked by Git; the current `.gitignore` ignores the `logs/` directory.
- Before submission, verify the report against the final scripts and output files, check `requirements.txt` on a clean environment, and ensure the required model artifacts are included in the repository or have documented regeneration steps.
