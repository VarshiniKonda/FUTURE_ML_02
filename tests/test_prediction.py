import joblib
import pandas as pd

from src.predict import TicketPredictor


def make_predictor(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression

    frame = pd.DataFrame({
        "processed_text": [
            "invoice duplicate urgent",
            "invoice refund",
            "application crash unable login",
            "login password reset",
        ],
        "category": ["Billing", "Refund", "Technical", "Technical"],
        "priority": ["High", "Low", "High", "Medium"],
    })
    category_model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    priority_model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    category_model.fit(frame["processed_text"], frame["category"])
    priority_model.fit(frame["processed_text"], frame["priority"])
    joblib.dump(category_model, tmp_path / "category_model.joblib")
    joblib.dump(priority_model, tmp_path / "priority_model.joblib")
    return TicketPredictor(tmp_path)


def test_prediction_output_and_priority_explanation(tmp_path):
    predictor = make_predictor(tmp_path)
    result = predictor.predict_ticket("Urgent outage", "The application is down")
    assert set(result) == {"predicted_category", "predicted_priority", "priority_explanation"}
    assert result["predicted_priority"] in {"High", "Medium", "Low"}
    assert "urgency" in result["priority_explanation"] or "down" in result["priority_explanation"] or "trained priority model" in result["priority_explanation"]


def test_empty_and_invalid_input(tmp_path):
    predictor = make_predictor(tmp_path)
    try:
        predictor.predict_ticket("", "")
        assert False, "Empty input should raise ValueError"
    except ValueError:
        pass
    try:
        predictor.predict_ticket("<br>", "!!!")
        assert False, "Invalid text should raise ValueError"
    except ValueError:
        pass


def test_missing_models_report_clear_error(tmp_path):
    predictor = TicketPredictor(tmp_path)
    try:
        predictor.predict_ticket("Login", "Cannot log in")
        assert False, "Missing models should raise FileNotFoundError"
    except FileNotFoundError as exc:
        assert "python main.py" in str(exc)


def test_batch_prediction(tmp_path):
    predictor = make_predictor(tmp_path)
    batch = pd.DataFrame({
        "subject": ["Urgent invoice", "Login problem"],
        "description": ["Charged twice", "Cannot log in"],
    })
    result = predictor.predict_batch(batch)
    assert len(result) == 2
    assert "predicted_category" in result
    assert "predicted_priority" in result
