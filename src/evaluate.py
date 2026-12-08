"""Model evaluation and report generation."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_recall_fscore_support,
)


def evaluate_predictions(y_true, y_pred) -> dict:
    """Calculate task metrics without relying on accuracy alone."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0,
    )
    labels = sorted(set(y_true) | set(y_pred))
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(macro_precision),
        "recall": float(macro_recall),
        "f1_score": float(f1_score(y_true, y_pred, average="macro")),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "per_class_precision": dict(zip(labels, precision.round(6))),
        "per_class_recall": dict(zip(labels, recall.round(6))),
        "per_class_f1": dict(zip(labels, f1.round(6))),
        "classification_report": report,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def save_evaluation(
    models: dict,
    test_frame: pd.DataFrame,
    target: str,
    task_name: str,
    output_dir: str | Path,
) -> tuple[pd.DataFrame, object]:
    """Evaluate models, save reports and choose the best macro-F1 model."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    reports = {}
    for name, model in models.items():
        y_pred = model.predict(test_frame["processed_text"])
        metrics = evaluate_predictions(test_frame[target], y_pred)
        reports[name] = metrics
        rows.append({
            "model": name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        })
        with open(output_dir / f"{task_name}_{name}_classification_report.txt", "w",
                  encoding="utf-8") as handle:
            handle.write(metrics["classification_report"])

        cm = pd.DataFrame(
            metrics["confusion_matrix"],
            index=metrics["labels"],
            columns=metrics["labels"],
        )
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set(
            title=f"{task_name.replace('_', ' ').title()} - {name} Confusion Matrix",
            xlabel="Predicted Label",
            ylabel="True Label",
        )
        fig.tight_layout()
        fig.savefig(output_dir / f"{task_name}_{name}_confusion_matrix.png", dpi=150)
        plt.close(fig)

    comparison = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    comparison.to_csv(output_dir / f"{task_name}_model_comparison.csv", index=False)
    with open(output_dir / f"{task_name}_evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(reports, handle, indent=2)
    best_name = str(comparison.iloc[0]["model"])
    return comparison, models[best_name]
