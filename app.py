"""Streamlit dashboard for Support Ticket Classification."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import TicketPredictor


PROJECT_ROOT = Path(__file__).resolve().parent
PROFILES = {
    "Synthetic demo (illustrative only)": "demo",
    "Authorized user dataset": "authorized",
}

st.set_page_config(
    page_title="Support Ticket Classification",
    page_icon="🎫",
    layout="wide",
)
st.title("Support Ticket Classification")
st.caption("Future Interns - Machine Learning Internship - Task 2")

available_profiles = [
    (label, key)
    for label, key in PROFILES.items()
    if (PROJECT_ROOT / "models" / key / "category_model.joblib").exists()
    and (PROJECT_ROOT / "models" / key / "priority_model.joblib").exists()
]
if not available_profiles:
    st.error("Saved models were not found. Run `python main.py` to train the synthetic demo models.")
    st.stop()

selected_label = st.sidebar.selectbox("Dataset and model", [item[0] for item in available_profiles])
profile_key = dict(available_profiles)[selected_label]
model_dir = PROJECT_ROOT / "models" / profile_key
report_dir = PROJECT_ROOT / "outputs" / "reports" / profile_key
visualization_dir = PROJECT_ROOT / "outputs" / "visualizations" / profile_key
processed_data = PROJECT_ROOT / "data" / "processed" / profile_key / "support_tickets_clean.csv"
predictor = TicketPredictor(model_dir)

frame = None
if processed_data.exists():
    frame = pd.read_csv(processed_data)
summary = {}
summary_path = report_dir / "dataset_summary.json"
if summary_path.exists():
    with open(summary_path, encoding="utf-8") as handle:
        summary = json.load(handle)
if profile_key == "demo":
    st.info("Synthetic demo data — all metrics are illustrative and do not represent real-world performance.")
else:
    st.info("Results shown are from an authorized user-provided dataset.")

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
    elif summary:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Tickets", f"{summary.get('total_tickets', summary.get('rows_after', 0)):,}")
        c2.metric("Categories", len(summary.get("category_counts", {})))
        c3.metric("Priority Levels", len(summary.get("priority_counts", {})))
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Category Summary")
            st.dataframe(pd.Series(summary.get("category_counts", {}), name="tickets"), use_container_width=True)
        with col2:
            st.subheader("Priority Summary")
            st.dataframe(pd.Series(summary.get("priority_counts", {}), name="tickets"), use_container_width=True)
    else:
        st.warning("Dataset summary is unavailable. Run `python main.py`.")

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
    available = [(name, visualization_dir / name) for name in chart_names if (visualization_dir / name).exists()]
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
            batch = pd.read_csv(uploaded, encoding="utf-8-sig")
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
        comparison = report_dir / f"{task}_model_comparison.csv"
        if comparison.exists():
            st.dataframe(pd.read_csv(comparison), use_container_width=True)
        else:
            st.warning(f"No {task} evaluation results found.")
        st.write("Confusion Matrices")
        if report_dir.exists():
            charts = sorted(report_dir.glob(f"{task}_*_confusion_matrix.png"))
            cols = st.columns(max(1, len(charts)))
            for col, chart in zip(cols, charts):
                col.image(str(chart), caption=chart.stem, use_container_width=True)
        report_files = sorted(report_dir.glob(f"{task}_*_classification_report.txt")) if report_dir.exists() else []
        if report_files:
            with st.expander("Classification Reports"):
                for report_file in report_files:
                    st.markdown(f"**{report_file.stem}**")
                    st.code(report_file.read_text(encoding="utf-8"))
