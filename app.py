"""Streamlit dashboard for Support Ticket Classification."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import TicketPredictor


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
VISUALIZATION_DIR = PROJECT_ROOT / "outputs" / "visualizations"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "support_tickets_clean.csv"

st.set_page_config(
    page_title="Support Ticket Classification",
    page_icon="🎫",
    layout="wide",
)
st.title("Support Ticket Classification")
st.caption("Future Interns - Machine Learning Internship - Task 2")

if not (MODEL_DIR / "category_model.joblib").exists() or not (MODEL_DIR / "priority_model.joblib").exists():
    st.error("Saved models were not found. Run `python main.py` before starting the dashboard.")

predictor = TicketPredictor(MODEL_DIR)

frame = None
if PROCESSED_DATA.exists():
    frame = pd.read_csv(PROCESSED_DATA)

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Ticket Analysis", "Predict Ticket", "Batch Prediction", "Model Performance"],
)

if page == "Overview":
    st.header("Overview")
    st.write(
        "This project cleans support ticket text, classifies tickets into support categories, "
        "and predicts High, Medium, or Low priority using TF-IDF and scikit-learn pipelines."
    )
    if frame is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Tickets", f"{len(frame):,}")
        c2.metric("Categories", frame["ticket_category"].nunique())
        c3.metric("Priority Levels", frame["ticket_priority"].nunique())
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Category Summary")
            st.dataframe(frame["ticket_category"].value_counts().rename("tickets"), use_container_width=True)
        with col2:
            st.subheader("Priority Summary")
            st.dataframe(frame["ticket_priority"].value_counts().rename("tickets"), use_container_width=True)
    else:
        st.warning("No processed dataset found. Run `python main.py`.")

elif page == "Ticket Analysis":
    st.header("Ticket Analysis")
    chart_names = [
        "category_distribution.png",
        "priority_distribution.png",
        "ticket_length_distribution.png",
        "frequent_words.png",
        "category_priority.png",
        "missing_values.png",
    ]
    available = [(name, VISUALIZATION_DIR / name) for name in chart_names if (VISUALIZATION_DIR / name).exists()]
    if not available:
        st.warning("Visualizations are not available. Run `python main.py`.")
    for name, path in available:
        st.image(str(path), caption=name.replace("_", " ").replace(".png", "").title(), use_container_width=True)

elif page == "Predict Ticket":
    st.header("Predict Ticket")
    subject = st.text_input("Ticket Subject")
    description = st.text_area("Ticket Description", height=180)
    if st.button("Predict", type="primary"):
        try:
            result = predictor.predict_ticket(subject, description)
            a, b = st.columns(2)
            a.success(f"Predicted Category: **{result['predicted_category']}**")
            b.warning(f"Predicted Priority: **{result['predicted_priority']}**")
            st.info(result["priority_explanation"])
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))

elif page == "Batch Prediction":
    st.header("Batch Prediction")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            st.subheader("Input Preview")
            st.dataframe(batch.head(), use_container_width=True)
            if st.button("Generate Predictions", type="primary"):
                try:
                    predictions = predictor.predict_batch(batch)
                    st.subheader("Prediction Results")
                    st.dataframe(predictions, use_container_width=True)
                    csv = predictions.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download predictions",
                        data=csv,
                        file_name="ticket_predictions.csv",
                        mime="text/csv",
                    )
                except (ValueError, FileNotFoundError) as exc:
                    st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")

else:
    st.header("Model Performance")
    for task in ("category", "priority"):
        st.subheader(task.title() + " Classification")
        comparison = REPORT_DIR / f"{task}_model_comparison.csv"
        if comparison.exists():
            st.dataframe(pd.read_csv(comparison), use_container_width=True)
        else:
            st.warning(f"No {task} evaluation results found.")
        st.write("Confusion Matrices")
        if REPORT_DIR.exists():
            charts = sorted(REPORT_DIR.glob(f"{task}_*_confusion_matrix.png"))
            cols = st.columns(max(1, len(charts)))
            for col, chart in zip(cols, charts):
                col.image(str(chart), caption=chart.stem, use_container_width=True)
        report_files = sorted(REPORT_DIR.glob(f"{task}_*_classification_report.txt")) if REPORT_DIR.exists() else []
        if report_files:
            with st.expander("Classification Reports"):
                for report_file in report_files:
                    st.markdown(f"**{report_file.stem}**")
                    st.code(report_file.read_text(encoding="utf-8"))
