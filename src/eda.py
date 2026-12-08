"""Exploratory data analysis and chart generation."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

sns.set_theme(style="whitegrid")


def generate_eda(frame: pd.DataFrame, text_column: str, output_dir: str | Path) -> dict:
    """Generate and save standard EDA charts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "total_tickets": int(len(frame)),
        "category_counts": frame["ticket_category"].value_counts().to_dict(),
        "priority_counts": frame["ticket_priority"].value_counts().to_dict(),
        "missing_values": frame.isna().sum().to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=frame, y="ticket_category", hue="ticket_category",
                  order=frame["ticket_category"].value_counts().index,
                  legend=False, ax=ax)
    ax.set(title="Support Ticket Category Distribution", xlabel="Number of Tickets", ylabel="Category")
    fig.tight_layout()
    fig.savefig(output_dir / "category_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=frame, x="ticket_priority", hue="ticket_priority",
                  order=["High", "Medium", "Low"], legend=False, ax=ax)
    ax.set(title="Support Ticket Priority Distribution", xlabel="Priority", ylabel="Number of Tickets")
    fig.tight_layout()
    fig.savefig(output_dir / "priority_distribution.png", dpi=150)
    plt.close(fig)

    lengths = frame[text_column].fillna("").astype(str).str.len()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(lengths, bins=30, kde=True, ax=ax)
    ax.set(title="Ticket Text Length Distribution", xlabel="Characters per Ticket", ylabel="Frequency")
    fig.tight_layout()
    fig.savefig(output_dir / "ticket_length_distribution.png", dpi=150)
    plt.close(fig)

    vectorizer = CountVectorizer(stop_words="english", max_features=20)
    matrix = vectorizer.fit_transform(frame[text_column].fillna("").astype(str))
    frequencies = matrix.sum(axis=0).A1
    words = pd.DataFrame({"word": vectorizer.get_feature_names_out(), "count": frequencies})
    words = words.sort_values("count", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=words, x="count", y="word", hue="word", legend=False, ax=ax)
    ax.set(title="20 Most Frequent Ticket Terms", xlabel="Frequency", ylabel="Term")
    fig.tight_layout()
    fig.savefig(output_dir / "frequent_words.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.countplot(data=frame, y="ticket_category", hue="ticket_priority",
                  hue_order=["High", "Medium", "Low"], ax=ax)
    ax.set(title="Category versus Priority Distribution",
           xlabel="Number of Tickets", ylabel="Category")
    fig.tight_layout()
    fig.savefig(output_dir / "category_priority.png", dpi=150)
    plt.close(fig)

    missing = frame.isna().sum().rename("missing").reset_index()
    missing = missing.rename(columns={"index": "column"})
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=missing, x="missing", y="column", hue="column", legend=False, ax=ax)
    ax.set(title="Missing Values by Column", xlabel="Missing Value Count", ylabel="Column")
    fig.tight_layout()
    fig.savefig(output_dir / "missing_values.png", dpi=150)
    plt.close(fig)

    return stats
