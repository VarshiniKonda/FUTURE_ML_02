"""Training utilities for ticket category and priority classifiers."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


RANDOM_STATE = 42


def split_data(frame: pd.DataFrame, target: str, test_size: float = 0.20):
    """Create a reproducible stratified split when every class has enough rows."""
    counts = frame[target].value_counts()
    stratify = frame[target] if counts.min() >= 2 and len(counts) >= 2 else None
    return train_test_split(
        frame, test_size=test_size, random_state=RANDOM_STATE,
        stratify=stratify,
    )


def candidate_pipelines() -> dict[str, Pipeline]:
    """Build the candidate text classification pipelines."""
    common = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_df=1.0)
    return {
        "Naive_Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**common)),
            ("classifier", MultinomialNB(alpha=0.2)),
        ]),
        "Logistic_Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**common)),
            ("classifier", LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE,
            )),
        ]),
        "Linear_SVC": Pipeline([
            ("tfidf", TfidfVectorizer(**common)),
            ("classifier", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
    }


def train_models(train_frame: pd.DataFrame, target: str) -> dict[str, Pipeline]:
    """Train and return all candidate models for one target task."""
    trained = {}
    for name, pipeline in candidate_pipelines().items():
        pipeline.fit(train_frame["processed_text"], train_frame[target])
        trained[name] = pipeline
    return trained


def save_model(model: Pipeline, path: str | Path) -> None:
    """Persist a complete preprocessing and classifier pipeline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
