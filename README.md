# Support Ticket Classification

Machine learning project for Future Interns – Machine Learning Internship – Task 2.

## Overview

The application cleans customer support ticket text, predicts a support category, and predicts **High**, **Medium**, or **Low** priority. It includes data loading, EDA, model evaluation, batch prediction, and a Streamlit dashboard.

## Problem Statement

Support teams need to organize incoming tickets and identify urgent requests consistently. This project compares TF-IDF text classifiers for category and priority prediction.

## Dataset

The included `data/demo/support_tickets_demo.csv` contains fictional support examples with subject, description, category, and priority labels. It contains no customer data and is included to make a fresh clone runnable.

The demo is synthetic. Its reports and model metrics are illustrative only and must not be interpreted as real-world performance.

To run with an authorized dataset you are permitted to use:

```powershell
python main.py --data data/raw/authorized_tickets.csv
```

Create `data/raw/` if needed and place your authorized CSV there. The CSV may use flexible subject, description, category, and priority column names (see `src/data_loader.py`). Raw and processed datasets remain excluded by `.gitignore`. Demo and authorized-user models, reports, and visualizations are stored separately so their evaluations are not combined.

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

Models are selected using macro F1 rather than accuracy alone. The complete TF-IDF and classifier pipeline is saved with joblib under `models/demo/` or `models/authorized/`.

## Model Evaluation

Evaluation reports, model comparison tables, classification reports, and confusion matrices are generated in `outputs/reports/demo/` or `outputs/reports/authorized/`. Demo metrics are explicitly marked synthetic and illustrative. Priority explanation is displayed separately and does not overwrite the trained ML prediction.

Demo pipeline results (60 synthetic tickets; illustrative only, not real-world performance):

| Task | Selected model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Category | Logistic Regression | 0.666667 | 0.638095 | 0.658730 |
| Priority | Logistic Regression | 0.416667 | 0.407407 | 0.407407 |

## Installation

```powers
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the ML Pipeline

```powers
python main.py
```

By default this uses the included synthetic demo CSV and saves its artifacts separately. To use an authorized real dataset, pass its path with `--data`.

## Launch the Dashboard

```powers
streamlit run app.py
```

## Run Tests

```powers
pytest -q
```

## Limitations

The small synthetic dataset is only for demonstrating the workflow; results are illustrative and do not estimate real-world performance. For meaningful evaluation, run the pipeline on a sufficiently large, representative, authorized dataset. Predictions may underperform for rare classes and domain vocabulary outside training data. Urgency explanations are based on detected phrases and are not a replacement for the trained priority model.

## Acknowledgements

Future Interns Machine Learning Internship. The optional Hugging Face support-ticket dataset is not included; use it only if you have authorization to process and redistribute it.

## License

MIT License. See `LICENSE`.
