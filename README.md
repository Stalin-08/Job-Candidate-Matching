# Job–Candidate Matching Engine Using NLP and Machine Learning

## 1. Project Overview

The Job–Candidate Matching Engine is an NLP and machine learning project designed to automate the initial screening and ranking of candidate CVs against job descriptions.

The system analyses candidate skills, experience, education, and textual information to identify and rank candidates according to their relevance to a given job description.

The project combines:

- TF-IDF text representation
- Word2Vec semantic embeddings
- String similarity-based skill matching
- Hybrid document ranking
- Linear Support Vector Machine (SVM) implemented from scratch
- Feed-forward Neural Network
- Sentiment analysis of recruiter feedback
- An integrated candidate-ranking application

The final application accepts a custom job description and generates a ranked candidate shortlist with semantic similarity scores, skill-match scores, classifier scores, and explanations of matched and missing skills.

## 2. Business Problem

Recruiters often need to manually review hundreds of CVs for a single job opening. This process can be time-consuming and may make it difficult to identify suitable candidates efficiently.

This project aims to:

- Reduce manual CV screening effort.
- Identify candidates whose skills align with job requirements.
- Rank candidates based on semantic relevance and skill overlap.
- Explain matched and missing skills.
- Analyse positive, neutral, and negative recruiter feedback.
- Provide a reproducible NLP-based candidate-matching pipeline.

The system is intended to support recruiters during initial screening rather than replace human recruitment decisions.

## 3. Dataset

The project uses a synthetic dataset created for academic experimentation.

### Dataset summary

| Dataset | Records |
|---|---:|
| Candidate CVs | 600 |
| Job descriptions | 6 |
| Recruiter feedback texts | 400 |
| Candidate–job pairs | 3,600 |

### Job families

The CV dataset covers six job families:

1. Data Science
2. Data Engineering
3. Software Engineering
4. Machine Learning Engineering
5. Web Development
6. Cybersecurity

Each job description contains approximately 200–400 words and represents one of the six job families.

### Data labelling

Candidate–job relevance is defined using job-family agreement.

A candidate is labelled relevant when their job family matches the job description's job family.

These labels are proxy labels, not human-verified recruitment decisions. Therefore, the evaluation measures agreement with the constructed job-family labels rather than actual hiring suitability.

### Candidate-level data splitting

The 3,600 candidate–job pairs were divided into training, validation, and test datasets by candidate ID.

| Split | Candidate–job pairs | Unique candidates |
|---|---:|---:|
| Training | 2,520 | 420 |
| Validation | 540 | 90 |
| Test | 540 | 90 |
| Total | 3,600 | 600 |

No candidate appears in more than one split. This prevents candidate-level information leakage between training, validation, and test datasets.

## 4. Project Components

### C1 — Data Preparation and Experimental Design

- Generated 600 synthetic candidate CVs and six job descriptions.
- Cleaned and normalized text.
- Applied tokenization and lemmatization.
- Separated structured features such as skills, education, and experience from free text.
- Created candidate–job relevance labels using job-family agreement.
- Split data by candidate ID into training, validation, and test datasets.
- Calculated corpus statistics and vocabulary information.
- Used fixed random seeds for reproducibility.

### C2 — Text Representation: TF-IDF vs Word2Vec

**TF-IDF**

- Implemented TF-IDF as a lexical representation baseline.
- Used cosine similarity to compare document representations.

**Word2Vec**

- Trained Word2Vec models using Gensim.
- Evaluated CBOW and Skip-gram architectures.
- Tested embedding dimensions of 50 and 100.
- Tested context-window sizes of 3 and 5.
- Compared mean pooling and TF-IDF-weighted mean pooling.
- Implemented OOV handling.
- Performed nearest-neighbour sanity checks.

The best validation configuration in the C2 pair-classification experiment was Skip-gram with 50 dimensions, window size 5, and TF-IDF-weighted mean pooling.

### C3 — Skill Matching Using String Similarity

- Developed a skill lexicon with aliases and technical variations.
- Handled variations such as Python/Python3/Py and sklearn/scikit-learn.
- Kept distinct technologies such as Java and JavaScript separate.
- Implemented SequenceMatcher similarity.
- Implemented character-trigram Jaccard similarity.
- Evaluated the approaches using 100 manually labelled skill pairs.
- Calculated precision, recall, and F1-score.
- Analysed false positives and false negatives.

### C4 — Document Ranking

- Ranked candidate CVs against job descriptions using cosine similarity.
- Compared TF-IDF and Word2Vec representations.
- Implemented mean-pooled Word2Vec document representations.
- Combined semantic similarity with skill-match scores.
- Evaluated Precision@K, Recall@K, MAP, NDCG@10, and MRR.
- Compared TF-IDF-only, Word2Vec-only, and hybrid configurations.
- Conducted top-10 ranking error analysis for two job descriptions.

### C5 — Linear SVM from Scratch

- Implemented a Linear SVM using hinge loss and L2 regularization.
- Used mini-batch subgradient descent.
- Experimented with different learning rates.
- Evaluated different regularization strengths.
- Compared training across different epoch counts.
- Evaluated the custom implementation against scikit-learn LinearSVC.
- Analysed L1 and L2 regularization behaviour.

The core custom SVM implementation does not use `sklearn.svm` for model training.

### C6 — Feed-Forward Neural Network

- Implemented a feed-forward neural network using PyTorch.
- Combined TF-IDF features, Word2Vec document embeddings, skill scores and engineered similarity features.
- Used 9,260 input features and one hidden layer with 128 neurons.
- Applied ReLU activation and dropout of 0.2.
- Used binary cross-entropy with logits and Adam optimizer.
- Applied early stopping based on validation loss.
- Evaluated learning curves and compared neural-network and SVM performance.

The updated model achieved 1.0000 accuracy and macro-F1 on both validation and test datasets. These results should be interpreted carefully because the dataset is synthetic and uses job-family proxy labels.

### C7 — Sentiment Analysis

- Generated 400 synthetic recruiter feedback texts.
- Used three sentiment classes: negative, neutral, and positive.
- Prepared stratified training, validation, and test splits.
- Implemented a custom SVM classifier using One-vs-Rest classification.
- Implemented a feed-forward neural network.
- Compared TF-IDF and Word2Vec representations.
- Evaluated accuracy, macro precision, macro recall, macro-F1, and confusion matrices.

### C8 — Integration and Reproducibility

- Integrated the ranking model and preprocessing pipeline.
- Developed a command-line application using `rank.py`.
- Accepted custom job-description input.
- Generated ranked candidate shortlists.
- Displayed semantic similarity, skill-match scores, and classifier scores.
- Explained matched and missing skills.
- Exported ranking results to CSV.
- Saved model and preprocessing artifacts for inference.

### C9 — Report and Decision Log

- Documented experimental methodology and results.
- Recorded model configurations and evaluation metrics.
- Analysed ranking and classification errors.
- Documented limitations and ethical considerations.
- Maintained a separate dated decision log.

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations |
| Pandas | Dataset processing |
| Scikit-learn | TF-IDF, preprocessing, and evaluation |
| Gensim | Word2Vec |
| NLTK | NLP preprocessing and lemmatization |
| PyTorch | Neural networks |
| SciPy | Sparse feature operations |
| Joblib | Saving preprocessing artifacts |
| Matplotlib | Visualizations |

## 6. Project Structure

```text
Job-Candidate-Matching/
│
├── data/
│   ├── synthetic/
│   └── processed/
│
├── src/
│   ├── evaluation/
│   ├── models/
│   │   └── inference.py
│   ├── neural_network/
│   ├── preprocessing/
│   ├── ranking/
│   ├── representations/
│   ├── sentiment/
│   ├── skill_matching/
│   └──