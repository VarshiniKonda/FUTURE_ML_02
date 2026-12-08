import joblib
import pandas as pd
import pytest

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


@pytest.mark.parametrize(
    ("subject_header", "description_header"),
    [
        ("Subject", "Description"),
        ("subject", "description"),
        ("ticket_subject", "ticket_description"),
        ("  Subject  ", "  Description  "),
        ("\ufeffSubject", "\ufeffDescription"),
        ("Subject", ""),
        ("", "Description"),
    ],
)
def test_batch_prediction_accepts_header_variants(
    tmp_path, subject_header, description_header
):
    predictor = make_predictor(tmp_path)
    values = {}
    if subject_header:
        values[subject_header] = ["Urgent invoice"]
    if description_header:
        values[description_header] = ["Charged twice"]
    batch = pd.DataFrame(values)
    result = predictor.predict_batch(batch)
    assert len(result) == 1
    assert "predicted_category" in result
    assert "predicted_priority" in result
    assert list(result.columns[:len(batch.columns)]) == list(batch.columns)


def test_batch_prediction_passes_both_fields_without_changing_input(tmp_path, monkeypatch):
    predictor = make_predictor(tmp_path)
    batch = pd.DataFrame({
        "Subject": ["Payment failure"],
        "Description": ["The payment did not complete."],
    })
    original = batch.copy(deep=True)
    received = []

    def fake_predict_ticket(subject, description):
        received.append((subject, description))
        return {
            "predicted_category": "Billing",
            "predicted_priority": "High",
            "priority_explanation": "Test explanation.",
        }

    monkeypatch.setattr(predictor, "predict_ticket", fake_predict_ticket)
    predictions = predictor.predict_batch(batch)

    assert received == [("Payment failure", "The payment did not complete.")]
    pd.testing.assert_frame_equal(batch, original)
    assert predictions.loc[0, "predicted_category"] == "Billing"


def test_batch_prediction_reads_bom_demo_csv(tmp_path):
    predictor = make_predictor(tmp_path)
    demo_csv = tmp_path / "batch_test.csv"
    demo_csv.write_text(
        "Subject,Description\nPayment failure,Payment was not confirmed.\n",
        encoding="utf-8-sig",
    )
    batch = pd.read_csv(demo_csv, encoding="utf-8-sig")
    original = batch.copy(deep=True)

    predictions = predictor.predict_batch(batch)

    assert len(predictions) == 1
    assert predictions["predicted_category"].ne("").all()
    assert predictions["predicted_priority"].isin(["High", "Medium", "Low"]).all()
    pd.testing.assert_frame_equal(batch, original)


def test_batch_prediction_rejects_missing_text_columns(tmp_path):
    predictor = make_predictor(tmp_path)
    with pytest.raises(ValueError, match="at least one usable text column"):
        predictor.predict_batch(pd.DataFrame({"Ticket ID": ["demo-1"]}))
