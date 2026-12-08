import pandas as pd

from src.data_loader import clean_dataset, load_dataset
from src.train import save_model, split_data, train_models


def test_dataset_loading_and_cleaning(tmp_path):
    source = tmp_path / "tickets.csv"
    pd.DataFrame({
        "Subject": ["Payment failed", "Crashing app", "Refund status"],
        "Description": ["Unable to pay", "The app crashes", "When is my refund?"],
        "Category": ["Billing", "Technical", "Refund"],
        "Priority": ["high", "critical", "low"],
    }).to_csv(source, index=False)
    frame, mapping = load_dataset(source)
    cleaned, stats = clean_dataset(frame, mapping)
    assert len(cleaned) == 3
    assert set(cleaned["ticket_priority"]) <= {"High", "Medium", "Low"}
    assert stats["dataset_kind"] == "real-public"


def test_category_and_priority_training(tmp_path):
    categories = ["Billing"] * 6 + ["Technical"] * 6
    priorities = ["High", "Low", "Medium"] * 4
    frame = pd.DataFrame({
        "processed_text": [f"sample ticket {i}" for i in range(12)],
        "ticket_category": categories,
        "ticket_priority": priorities,
    })
    category_train, _ = split_data(frame, "ticket_category")
    category_models = train_models(category_train, "ticket_category")
    assert category_models

    priority_train, _ = split_data(frame, "ticket_priority")
    priority_models = train_models(priority_train, "ticket_priority")
    assert priority_models
    path = tmp_path / "model.joblib"
    save_model(priority_models["Naive_Bayes"], path)
    assert path.exists()
