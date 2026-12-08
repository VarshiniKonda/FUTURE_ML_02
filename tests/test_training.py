from pathlib import Path

import pandas as pd

from src.data_loader import clean_dataset, load_dataset
from src.predict import TicketPredictor
from src.preprocessing import preprocess_text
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
    assert stats["dataset_kind"] == "authorized-user"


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


def test_demo_dataset_loads_trains_and_predicts(tmp_path):
    demo_path = Path(__file__).resolve().parents[1] / "data" / "demo" / "support_tickets_demo.csv"
    frame, mapping = load_dataset(demo_path)
    cleaned, stats = clean_dataset(frame, mapping)
    assert stats["dataset_kind"] == "synthetic-demo"
    assert set(cleaned["ticket_category"]) == {
        "Billing Inquiry", "Technical Issue", "Cancellation Request",
        "Product Inquiry", "Refund Request",
    }
    assert set(cleaned["ticket_priority"]) == {"High", "Medium", "Low"}
    demo_text = " ".join(
        cleaned["ticket_subject"].tolist() + cleaned["ticket_description"].tolist()
    )
    assert "@" not in demo_text
    assert not any(character.isdigit() for character in demo_text)
    cleaned["processed_text"] = cleaned["ticket_text"].map(preprocess_text)

    for target, model_filename in (
        ("ticket_category", "category_model.joblib"),
        ("ticket_priority", "priority_model.joblib"),
    ):
        train_frame, _ = split_data(cleaned, target)
        models = train_models(train_frame, target)
        save_model(models["Linear_SVC"], tmp_path / model_filename)

    predictor = TicketPredictor(tmp_path)
    single = predictor.predict_ticket("App login unavailable", "I cannot access the service.")
    assert single["predicted_category"] in set(cleaned["ticket_category"])
    assert single["predicted_priority"] in {"High", "Medium", "Low"}

    batch = predictor.predict_batch(pd.DataFrame({
        "Ticket Subject": ["Invoice question", "Application crash"],
        "Ticket Description": ["Please explain a charge.", "The application is down."],
    }))
    assert len(batch) == 2
    assert batch["predicted_category"].ne("").all()
    assert batch["predicted_priority"].isin(["High", "Medium", "Low"]).all()
