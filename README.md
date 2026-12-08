# Support Ticket Classification

Machine learning project for Future Interns – Machine Learning Internship – Task 2.

## Overview

The application cleans customer support ticket text, predicts a support category, and predicts **High**, **Medium**, or **Low** priority. It includes data loading, EDA, model evaluation, batch prediction, and a Streamlit dashboard.

## Problem Statement

Support teams need to organize incoming tickets and identify urgent requests consistently. This project compares TF-IDF text classifiers for category and priority prediction.

## Dataset and Source

The completed pipeline uses the public Hugging Face dataset:

- Dataset: `gorkemsevinc/customer_support_tickets`
- Source: https://huggingface.co/datasets/gorkemsevinc/customer_support_tickets
- Original download URL: https://huggingface.co/datasets/gorkemsevinc/customer_support_tickets/resolve/main/data/train-00000-of-00001.parquet
- Raw data: `data/raw/support_tickets.csv`
- Processed data: `data/processed/support_tickets_clean.csv`

The priority labels are normalized as `critical` or `high` → `High`, `medium` → `Medium`, and `low` → `Low`. The loader supports flexible subject, description, category, and priority column names.

Dataset files are not included in this repository: the source contains customer-email fields and its dataset card does not specify redistribution terms. Download the source from the link above, convert it to CSV, and place it at `data/raw/support_tickets.csv` before running the pipeline. To use another CSV, use that same path and column names similar to those in the dataset or the flexible aliases documented in `src/data_loader.py`.

## Technologies

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib, NLTK, Streamlit, pytest.

## Project Structure

```text
data/          raw and cleaned datasets
src/           loading, preprocessing, EDA, training, evaluation, prediction
models/        saved category and priority pipelines
outputs/       visualizations and evaluation reports
tests/         pytest suite
app.py         Streamlit dashboard
main.py        complete reproducible ML workflow
```

## Preprocessing

Text is normalized, HTML and URLs are removed, special characters are cleaned, whitespace is standardized, and stopwords are removed while preserving negations and support terms such as `not`, `failed`, `unable`, and `urgent`. Subject and description are combined before transformation.

## Machine Learning Models

The category and priority tasks each use three TF-IDF pipelines:

- Multinomial Naive Bayes
- Logistic Regression with class balancing
- Linear SVC with class balancing

Models are selected using macro F1 rather than accuracy alone. The complete TF-IDF and classifier pipeline is saved with joblib.

## Model Evaluation

Evaluation reports, model comparison tables, classification reports, and confusion matrices are generated in `outputs/reports/`. Priority explanation is transparent and term-based; it is displayed separately and does not overwrite the trained ML prediction.

Actual completed-run results:

| Task | Selected model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Category | Linear SVC | 0.203660 | 0.202603 | 0.202805 |
| Priority | Linear SVC | 0.399646 | 0.338110 | 0.387050 |

The category and priority results are limited real-dataset evaluation scores; they do not indicate that the project is performing at a production-ready level. Detailed comparison tables and reports are in `outputs/reports/`.

## Installation

```powers
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

## Run the ML Pipeline

```powers
python main.py
```

## Launch the Dashboard

```powers
streamlit run app.py
```

## Run Tests

```powers
pytest -q
```

## Limitations

Predictions may underperform for rare classes and domain vocabulary outside the training data. Priority is influenced by class balance and ticket-writing style. Urgency explanations are based on detected phrases and are not a replacement for the trained priority model.

## Acknowledgements

Future Interns Machine Learning Internship and the Hugging Face dataset provider `gorkemsevinc`.

## License

MIT License. See `LICENSE`.
