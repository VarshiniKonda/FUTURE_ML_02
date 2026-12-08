"""Single entry point for the Support Ticket Classification ML workflow."""

import argparse
import json
import sys
from pathlib import Path

from src.data_loader import clean_dataset, load_dataset
from src.eda import generate_eda
from src.evaluate import save_evaluation
from src.preprocessing import preprocess_text
from src.train import RANDOM_STATE, save_model, split_data, train_models


PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_DATA = PROJECT_ROOT / "data" / "demo" / "support_tickets_demo.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train support ticket classifiers.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEMO_DATA,
        help="Authorized CSV or Parquet input (defaults to the included synthetic demo CSV).",
    )
    args = parser.parse_args(argv)
    data_path = args.data if args.data.is_absolute() else PROJECT_ROOT / args.data

    print("[1/10] Loading dataset...")
    try:
        frame, mapping = load_dataset(data_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Dataset error: {exc}")
        print("Provide a CSV/Parquet file with subject, description, category, and priority columns.")
        return 1

    print("[2/10] Cleaning dataset...")
    cleaned, stats = clean_dataset(frame, mapping)
    dataset_key = "demo" if stats["dataset_kind"] == "synthetic-demo" else "authorized"
    processed_data = PROJECT_ROOT / "data" / "processed" / dataset_key / "support_tickets_clean.csv"
    model_dir = PROJECT_ROOT / "models" / dataset_key
    report_dir = PROJECT_ROOT / "outputs" / "reports" / dataset_key
    visualization_dir = PROJECT_ROOT / "outputs" / "visualizations" / dataset_key
    processed_data.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed_data, index=False)
    print(f"  Kept {len(cleaned)} of {stats['rows_before']} source rows")
    print(f"  Dataset type: {stats['dataset_kind']}")

    print("[3/10] Applying reproducible text preprocessing...")
    cleaned["processed_text"] = cleaned["ticket_text"].map(preprocess_text)
    cleaned = cleaned[cleaned["processed_text"].str.strip().ne("")].copy()
    cleaned.to_csv(processed_data, index=False)

    print("[4/10] Generating exploratory visualizations...")
    eda_stats = generate_eda(cleaned, "processed_text", visualization_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / "dataset_summary.json", "w", encoding="utf-8") as handle:
        json.dump({**stats, **eda_stats, "random_state": RANDOM_STATE}, handle, indent=2)

    print("[5/10] Creating category train-test split...")
    category_train, category_test = split_data(cleaned, "ticket_category")
    print("[6/10] Training category classifiers...")
    category_models = train_models(category_train, "ticket_category")
    category_comparison, category_best = save_evaluation(
        category_models, category_test, "ticket_category", "category",
        report_dir,
    )
    save_model(category_best, model_dir / "category_model.joblib")

    print("[7/10] Creating priority train-test split...")
    priority_train, priority_test = split_data(cleaned, "ticket_priority")
    print("[8/10] Training priority classifiers...")
    priority_models = train_models(priority_train, "ticket_priority")
    priority_comparison, priority_best = save_evaluation(
        priority_models, priority_test, "ticket_priority", "priority",
        report_dir,
    )
    save_model(priority_best, model_dir / "priority_model.joblib")

    print("[9/10] Saving models and evaluation reports...")
    print("Category model comparison:")
    print(category_comparison.to_string(index=False))
    print("Priority model comparison:")
    print(priority_comparison.to_string(index=False))

    print("[10/10] Pipeline complete.")
    print(f"  Models: {model_dir}")
    print(f"  Reports: {report_dir}")
    print(f"  Visualizations: {visualization_dir}")
    print(f"  Cleaned data: {processed_data}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
