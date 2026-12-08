"""Dataset loading and cleaning utilities."""

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "subject": ["ticket subject", "subject", "title", "summary"],
    "description": ["combined text", "description", "ticket description", "body", "message", "customer email"],
    "category": ["ticket type", "category", "ticket category", "type", "label"],
    "priority": ["ticket priority", "priority", "urgency", "severity"],
}


def _match_column(columns: Iterable[str], aliases: list[str]) -> str | None:
    normalized = {str(c).strip().lower(): c for c in columns}
    for alias in aliases:
        if alias in normalized:
            return str(normalized[alias])
    return None


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load a CSV or Parquet dataset and map flexible column names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    else:
        raise ValueError("Dataset must be a CSV or Parquet file.")

    mapping = {}
    for logical_name, aliases in COLUMN_ALIASES.items():
        matched = _match_column(frame.columns, aliases)
        if matched:
            mapping[logical_name] = matched

    required = {"subject", "description", "category", "priority"}
    missing = required - set(mapping)
    if missing:
        raise ValueError(
            "Could not map required columns: "
            + ", ".join(sorted(missing))
            + ". Available columns: "
            + ", ".join(map(str, frame.columns))
        )
    return frame, mapping


def normalize_priority(value: object) -> str | None:
    """Normalize priority labels to High, Medium, or Low."""
    if pd.isna(value):
        return None
    label = str(value).strip().lower()
    if label in {"high", "critical", "urgent", "p1", "1", "highest", "severe"}:
        return "High"
    if label in {"medium", "moderate", "normal", "p2", "2"}:
        return "Medium"
    if label in {"low", "minor", "p3", "3", "lowest"}:
        return "Low"
    return None


def clean_dataset(frame: pd.DataFrame, mapping: dict) -> tuple[pd.DataFrame, dict]:
    """Clean missing values, targets, duplicates, and text fields."""
    cleaned = frame.copy()
    missing_before = int(cleaned.isna().sum().sum())
    duplicate_before = int(cleaned.duplicated().sum())

    subject_col = mapping["subject"]
    description_col = mapping["description"]

    cleaned["ticket_subject"] = cleaned[subject_col].fillna("").astype(str).str.strip()
    cleaned["ticket_description"] = cleaned[description_col].fillna("").astype(str).str.strip()
    cleaned["ticket_text"] = (
        cleaned["ticket_subject"].str.strip()
        + " "
        + cleaned["ticket_description"].str.strip()
    ).str.strip()
    cleaned["ticket_category"] = cleaned[mapping["category"]].fillna("").astype(str).str.strip()
    cleaned["ticket_priority"] = cleaned[mapping["priority"]].map(normalize_priority)

    cleaned["ticket_category"] = cleaned["ticket_category"].str.replace(r"\s+", " ", regex=True)
    cleaned["ticket_category"] = cleaned["ticket_category"].str.title()
    kind_column = _match_column(cleaned.columns, ["dataset kind"])
    dataset_kind = "authorized-user"
    if kind_column:
        kinds = cleaned[kind_column].dropna().astype(str).str.strip().str.lower().unique()
        if len(kinds) == 1 and kinds[0] == "synthetic-demo":
            dataset_kind = "synthetic-demo"
    cleaned = cleaned[
        cleaned["ticket_text"].str.strip().ne("")
        & cleaned["ticket_category"].str.strip().ne("")
        & cleaned["ticket_priority"].isin(["High", "Medium", "Low"])
    ].copy()
    cleaned = cleaned.drop_duplicates(subset=["ticket_text", "ticket_category", "ticket_priority"])

    stats = {
        "rows_before": int(len(frame)),
        "rows_after": int(len(cleaned)),
        "missing_values_before": missing_before,
        "duplicates_before": duplicate_before,
        "dataset_kind": dataset_kind,
    }
    return cleaned.reset_index(drop=True), stats


def create_synthetic_demo(path: Path, rows: int = 360) -> pd.DataFrame:
    """Create a clearly labelled synthetic demo when no real CSV is available."""
    rng = np.random.default_rng(42)
    examples = {
        "Billing Inquiry": [
            ("Duplicate invoice charge", "I was charged twice and need a refund urgently."),
            ("Payment failed", "My card failed but the invoice is still marked unpaid."),
        ],
        "Technical Issue": [
            ("App crashes", "The application crashes every time and I cannot access my account."),
            ("Login not working", "Unable to log in after password reset."),
        ],
        "Cancellation Request": [
            ("Cancel subscription", "Please cancel my subscription immediately."),
            ("Close account", "I want to close the account and stop all renewals."),
        ],
        "Product Inquiry": [
            ("Feature availability", "Does the premium plan include export to PDF?"),
            ("Compatibility question", "Is this device compatible with Windows 11?"),
        ],
        "Refund Request": [
            ("Refund status", "My refund has been pending for two weeks."),
            ("Return request", "I need to return a defective item and receive a refund."),
        ],
    }
    priorities = ["High", "Medium", "Low"]
    records = []
    for i in range(rows):
        category = list(examples)[i % len(examples)]
        subject, description = examples[category][rng.integers(0, len(examples[category]))]
        priority = priorities[i % 3]
        if "urgent" in description.lower() or "immediately" in description.lower():
            priority = "High"
        records.append(
            {"Ticket Subject": subject, "Ticket Description": description,
             "Ticket Type": category, "Ticket Priority": priority,
             "dataset_kind": "synthetic-demo"}
        )
    frame = pd.DataFrame(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
