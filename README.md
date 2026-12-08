# Support Ticket Classification

Machine learning project for Future Interns – Machine Learning Internship – Task 2.

## Overview

This project classifies customer support tickets by category and predicts priority as **High**, **Medium**, or **Low**. It includes text preprocessing, model training, evaluation, batch prediction, and a Streamlit dashboard.

## Problem Statement

Support teams need to organize incoming tickets and identify urgent requests. This project uses TF-IDF text classification to automate ticket categorization and priority prediction.

## Dataset

The included `data/demo/support_tickets_demo.csv` contains 60 fictional support tickets across five categories and three priority levels. It contains no customer data.

**Demo metrics are illustrative only and do not represent real-world model performance.**

To use an authorized dataset:

```bash
python main.py --data data/raw/authorized_tickets.csv
```

Place the CSV inside `data/raw/`. Raw and processed datasets are excluded from Git. Demo and authorized-user artifacts are stored separately.

## Technologies

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, NLTK, Streamlit, joblib, pytest.

## Machine Learning Models

Three TF-IDF classifiers are compared for both category and priority prediction:

- Multinomial Naive Bayes
- Logistic Regression
- Linear SVC

Models are selected using macro F1 score. The trained pipelines are saved using joblib.

## Model Evaluation

Evaluation includes accuracy, macro F1, weighted F1, classification reports, and confusion matrices.

Demo results (60 synthetic tickets):

| Task | Selected Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Category | Logistic Regression | 0.6667 | 0.6381 | 0.6587 |
| Priority | Logistic Regression | 0.4167 | 0.4074 | 0.4074 |

These results are for demonstration only.

## Installation

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

## Launch the Dashboard

```bash
streamlit run app.py
```

## Run Tests

```bash
pytest -q
```

## Limitations

Model performance depends on the size and quality of the training dataset. Predictions may be less reliable for rare categories and unfamiliar ticket text. Priority explanations based on detected phrases are supplementary and do not replace the trained model prediction.

## License

MIT License. See `LICENSE`.
