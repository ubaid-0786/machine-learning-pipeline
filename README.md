# Machine Learning Pipeline

A reusable machine learning workflow built with Python and Scikit-learn.

## Features

- Train/test data splitting
- Feature scaling with StandardScaler
- Logistic Regression training
- Accuracy, confusion matrix, and classification report
- Complete trained pipeline saved with Joblib
- Metrics and predictions exported to files

## Tech Stack

Python, Pandas, Scikit-learn, Joblib

## Run

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\src\pipeline.py
```

## Output

The trained pipeline is saved in `models/ml_pipeline.joblib`. Metrics and predictions are exported to `reports/`.

## Dataset

Uses the Breast Cancer Wisconsin Diagnostic dataset available through Scikit-learn.

## Disclaimer

Educational machine learning workflow only. This is not a medical diagnosis system.
