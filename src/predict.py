"""Reusable single-ticket and batch prediction utilities."""

import re
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd

from .preprocessing import preprocess_text


URGENCY_TERMS = {
    "urgent": "The ticket uses the explicit urgency term 'urgent'.",
    "immediately": "The ticket requests immediate action.",
    "asap": "The ticket asks for action as soon as possible.",
    "down": "The ticket indicates a service or system may be unavailable.",
    "outage": "The ticket mentions an outage.",
    "crash": "The ticket reports an application crash.",
    "failed": "The ticket reports a failure.",
    "unable": "The ticket says the user is unable to complete a task.",
    "not working": "The ticket says a service or feature is not working.",
    "security": "The ticket has a potential security concern.",
    "breach": "The ticket mentions a possible security breach.",
    "data loss": "The ticket reports possible data loss.",
    "refund": "The ticket requests a refund.",
}


def _normalize_column_name(column: object) -> str:
    """Normalize CSV headers, including BOMs and irregular whitespace."""
    normalized = str(column).replace("\ufeff", "").strip().casefold()
    return re.sub(r"\s+", " ", normalized)


class TicketPredictor:
    """Load saved category and priority pipelines and make predictions."""

    def __init__(self, models_dir: str | Path = "models"):
        self.models_dir = Path(models_dir)
        self.category_model = self._load_optional("category_model.joblib")
        self.priority_model = self._load_optional("priority_model.joblib")

    def _load_optional(self, filename: str):
        path = self.models_dir / filename
        if not path.exists():
            return None
        return joblib.load(path)

    @property
    def ready(self) -> bool:
        return self.category_model is not None and self.priority_model is not None

    @staticmethod
    def explain_priority(subject: str, description: str, priority: str) -> str:
        text = f"{subject or ''} {description or ''}".lower()
        matches = []
        for term, explanation in URGENCY_TERMS.items():
            if term in text:
                matches.append(explanation)
        if matches:
            return " ".join(matches[:3])
        return (
            f"The trained priority model predicted {priority}; "
            "no strong urgency phrase was detected in the supplied text."
        )

    def predict_ticket(self, subject: object = "", description: object = "") -> dict:
        subject_text = "" if subject is None else str(subject).strip()
        description_text = "" if description is None else str(description).strip()
        combined = f"{subject_text} {description_text}".strip()
        if not combined:
            raise ValueError("Subject and description cannot both be empty.")
        if not preprocess_text(combined):
            raise ValueError("The supplied ticket text contains no usable words.")
        if not self.ready:
            raise FileNotFoundError(
                "Saved models are missing. Run 'python main.py' to train and save the pipeline."
            )
        processed = preprocess_text(combined)
        category = str(self.category_model.predict([processed])[0])
        priority = str(self.priority_model.predict([processed])[0])
        if priority not in supported_priorities():
            priority = "Medium"
        return {
            "predicted_category": category,
            "predicted_priority": priority,
            "priority_explanation": self.explain_priority(subject_text, description_text, priority),
        }

    def predict_batch(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Predict a batch using subject/description or flexible text columns."""
        columns = {_normalize_column_name(column): column for column in frame.columns}
        subject_col = next(
            (columns[name] for name in ("subject", "ticket_subject", "ticket subject", "title") if name in columns),
            None,
        )
        description_col = next(
            (columns[name] for name in (
                "description", "ticket_description", "ticket description",
                "body", "message", "customer email", "combined text",
            )
             if name in columns),
            None,
        )
        if subject_col is None and description_col is None:
            raise ValueError(
                "CSV needs at least one usable text column: Subject, ticket_subject, "
                "Description, or ticket_description."
            )
        output = frame.copy()
        categories = []
        priorities = []
        explanations = []
        for _, row in output.iterrows():
            subject = "" if subject_col is None else row[subject_col]
            description = "" if description_col is None else row[description_col]
            try:
                result = self.predict_ticket(subject, description)
                categories.append(result["predicted_category"])
                priorities.append(result["predicted_priority"])
                explanations.append(result["priority_explanation"])
            except ValueError:
                categories.append("")
                priorities.append("")
                explanations.append("Invalid or empty ticket text.")
        output["predicted_category"] = categories
        output["predicted_priority"] = priorities
        output["priority_explanation"] = explanations
        return output


def supported_priorities() -> set[str]:
    return {"High", "Medium", "Low"}
