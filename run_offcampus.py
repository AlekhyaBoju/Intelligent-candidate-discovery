from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RankingWeights:
    semantic: float = 0.45
    skill_overlap: float = 0.20
    experience_fit: float = 0.15
    recency: float = 0.10
    activity: float = 0.10


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).lower().split())


def tokenize(text: str) -> set[str]:
    return {token for token in text.split() if len(token) > 2}


def extract_required_years(job_text: str) -> float:
    import re

    matches = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", job_text.lower())
    return float(matches[0]) if matches else 0.0


def score_experience(candidate_years: float, required_years: float) -> float:
    if required_years <= 0:
        return 1.0
    gap = abs(candidate_years - required_years)
    return float(np.exp(-gap / max(required_years, 1.0)))


def score_recency(months_since_last_activity: float) -> float:
    if months_since_last_activity < 0:
        return 0.0
    return float(np.exp(-months_since_last_activity / 12.0))


def score_activity(activity_signal: float, max_value: float) -> float:
    if max_value <= 0:
        return 0.0
    return float(np.clip(activity_signal / max_value, 0.0, 1.0))


def rank_candidates(job_description: str, candidates: pd.DataFrame, weights: RankingWeights | None = None) -> pd.DataFrame:
    weights = weights or RankingWeights()
    data = candidates.copy()

    text_columns = ["headline", "summary", "skills", "career_history", "activity_notes"]
    for column in text_columns:
        data[column] = data[column].map(normalize_text)

    job_text = normalize_text(job_description)
    corpus = [job_text] + (
        data["headline"] + " " + data["summary"] + " " + data["skills"] + " " + data["career_history"] + " " + data["activity_notes"]
    ).tolist()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    semantic_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).ravel()

    job_tokens = tokenize(job_text)
    skill_overlap_scores = []
    required_years = extract_required_years(job_text)
    max_activity = float(data["activity_score"].max()) if len(data) else 1.0

    for _, row in data.iterrows():
        candidate_tokens = tokenize(f"{row['headline']} {row['summary']} {row['skills']} {row['career_history']} {row['activity_notes']}")
        overlap = len(job_tokens & candidate_tokens)
        skill_overlap_scores.append(overlap / max(len(job_tokens), 1))

    data["semantic_score"] = semantic_scores
    data["skill_overlap_score"] = skill_overlap_scores
    data["experience_score"] = data["years_experience"].map(lambda years: score_experience(float(years), required_years))
    data["recency_score"] = data["months_since_last_activity"].map(score_recency)
    data["activity_score_norm"] = data["activity_score"].map(lambda score: score_activity(float(score), max_activity))

    data["final_score"] = (
        weights.semantic * data["semantic_score"]
        + weights.skill_overlap * data["skill_overlap_score"]
        + weights.experience_fit * data["experience_score"]
        + weights.recency * data["recency_score"]
        + weights.activity * data["activity_score_norm"]
    )

    return data.sort_values(["final_score", "semantic_score", "experience_score"], ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    job_description = (
        "Senior Machine Learning Engineer — Talent Intelligence Platform. "
        "You will design and implement semantic matching and ranking components for candidate discovery, "
        "build reproducible data pipelines, own model evaluation and monitoring, and help ship production-ready services. "
        "Responsibilities include: architecting retrieval and ranking flows, iterating on features and signals, "
        "and collaborating with product and infra teams to deploy models.\n\n"
        "Qualifications: 5+ years experience in NLP, information retrieval, recommender systems, or related fields. "
        "Strong Python and ML engineering skills, familiarity with scikit-learn and modern embedding approaches, "
        "experience with data pipelines and production deployment, and good software engineering practices."
    )

    candidates = pd.DataFrame(
        [
            {
                "candidate_id": "C-101",
                "headline": "ML engineer focused on search and ranking",
                "summary": "Built semantic retrieval, candidate matching, and ranking systems with Python and scikit-learn.",
                "skills": "python, scikit-learn, nlp, ranking, search, embeddings, data pipelines",
                "career_history": "7 years in applied machine learning at hiring and marketplace products",
                "activity_notes": "recently updated profile and completed assessments",
                "years_experience": 7.0,
                "months_since_last_activity": 1.0,
                "activity_score": 92.0,
            },
            {
                "candidate_id": "C-102",
                "headline": "Backend engineer with strong APIs",
                "summary": "Built reliable services and internal tooling.",
                "skills": "python, fastapi, postgres, docker, kubernetes",
                "career_history": "6 years in backend engineering",
                "activity_notes": "active on platform but limited ML exposure",
                "years_experience": 6.0,
                "months_since_last_activity": 2.0,
                "activity_score": 70.0,
            },
            {
                "candidate_id": "C-103",
                "headline": "Data scientist with recommendation systems background",
                "summary": "Worked on feature engineering, experimentation, and ranking models.",
                "skills": "python, xgboost, recommendation systems, mlops, sql",
                "career_history": "5 years across analytics and machine learning teams",
                "activity_notes": "profile refreshed recently",
                "years_experience": 5.0,
                "months_since_last_activity": 0.5,
                "activity_score": 85.0,
            },
            {
                "candidate_id": "C-104",
                "headline": "Research engineer — NLP & embeddings",
                "summary": "Developed sentence-transformer pipelines and productionized embedding search for retrieval tasks.",
                "skills": "python, pytorch, sentence-transformers, faiss, nlp, embeddings",
                "career_history": "4 years building retrieval systems and embedding infra",
                "activity_notes": "active contributor to open-source repos",
                "years_experience": 4.0,
                "months_since_last_activity": 3.0,
                "activity_score": 88.0,
            },
            {
                "candidate_id": "C-105",
                "headline": "ML Infrastructure Engineer",
                "summary": "Led MLOps initiatives: CI/CD for models, monitoring, and scalable feature stores.",
                "skills": "mlops, kubernetes, airflow, data pipelines, python",
                "career_history": "8 years across infra and ML platforms",
                "activity_notes": "recent talks at meetups",
                "years_experience": 8.0,
                "months_since_last_activity": 6.0,
                "activity_score": 75.0,
            },
            {
                "candidate_id": "C-106",
                "headline": "Early-career ML Engineer",
                "summary": "Worked on model prototyping, evaluation, and production handoffs in startup settings.",
                "skills": "python, pandas, scikit-learn, experimentation",
                "career_history": "2 years as ML engineer at startups",
                "activity_notes": "recently completed online specialization in NLP",
                "years_experience": 2.0,
                "months_since_last_activity": 0.2,
                "activity_score": 95.0,
            },
        ]
    )

    ranked_shortlist = rank_candidates(job_description, candidates)
    output = ranked_shortlist[
        [
            "candidate_id",
            "final_score",
            "semantic_score",
            "skill_overlap_score",
            "experience_score",
            "recency_score",
            "activity_score_norm",
        ]
    ]

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ranked_shortlist.csv"
    json_path = out_dir / "ranked_shortlist.json"

    output.to_csv(csv_path, index=False)
    output.to_json(json_path, orient="records", indent=2)

    print(f"Saved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(output.to_string(index=False))
