"""Single entry point for the Support Ticket Classification ML workflow."""

import json
import sys
from pathlib import Path

from src.data_loader import clean_dataset, load_dataset
from src.eda import generate_eda
from src.evaluate import save_evaluation
from src.preprocessing import preprocess_text
from src.train import RANDOM_STATE, save_model, split_data, train_models


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "support_tickets.csv"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "support_tickets_clean.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
VISUALIZATION_DIR = PROJECT_ROOT / "outputs" / "visualizations"


def main() -> int:
    print("[1/10] Loading dataset...")
    try:
        frame, mapping = load_dataset(RAW_DATA)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Dataset error: {exc}")
        print("Create data/raw/support_tickets.csv and run again.")
        return 1

    print("[2/10] Cleaning dataset...")
    cleaned, stats = clean_dataset(frame, mapping)
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_DATA, index=False)
    print(f"  Kept {len(cleaned)} of {stats['rows_before']} source rows")

    print("[3/10] Applying reproducible text preprocessing...")
    cleaned["processed_text"] = cleaned["ticket_text"].map(preprocess_text)
    cleaned = cleaned[cleaned["processed_text"].str.strip().ne("")].copy()
    cleaned.to_csv(PROCESSED_DATA, index=False)

    print("[4/10] Generating exploratory visualizations...")
    eda_stats = generate_eda(cleaned, "processed_text", VISUALIZATION_DIR)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_DIR / "dataset_summary.json", "w", encoding="utf-8") as handle:
        json.dump({**stats, **eda_stats, "random_state": RANDOM_STATE}, handle, indent=2)

    print("[5/10] Creating category train-test split...")
    category_train, category_test = split_data(cleaned, "ticket_category")
    print("[6/10] Training category classifiers...")
    category_models = train_models(category_train, "ticket_category")
    category_comparison, category_best = save_evaluation(
        category_models, category_test, "ticket_category", "category",
        REPORT_DIR,
    )
    save_model(category_best, MODEL_DIR / "category_model.joblib")

    print("[7/10] Creating priority train-test split...")
    priority_train, priority_test = split_data(cleaned, "ticket_priority")
    print("[8/10] Training priority classifiers...")
    priority_models = train_models(priority_train, "ticket_priority")
    priority_comparison, priority_best = save_evaluation(
        priority_models, priority_test, "ticket_priority", "priority",
        REPORT_DIR,
    )
    save_model(priority_best, MODEL_DIR / "priority_model.joblib")

    print("[9/10] Saving models and evaluation reports...")
    print("Category model comparison:")
    print(category_comparison.to_string(index=False))
    print("Priority model comparison:")
    print(priority_comparison.to_string(index=False))

    print("[10/10] Pipeline complete.")
    print(f"  Models: {MODEL_DIR}")
    print(f"  Reports: {REPORT_DIR}")
    print(f"  Visualizations: {VISUALIZATION_DIR}")
    print(f"  Cleaned data: {PROCESSED_DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
