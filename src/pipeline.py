from pathlib import Path
import json, joblib, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR, REPORT_DIR = BASE_DIR / "models", BASE_DIR / "reports"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    data = load_breast_cancer(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)
    pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=2000, random_state=42))])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    print("=== MACHINE LEARNING PIPELINE ===")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\n=== CONFUSION MATRIX ===\n", matrix)
    print("\n=== CLASSIFICATION REPORT ===\n", classification_report(y_test, predictions))
    joblib.dump(pipeline, MODEL_DIR / "ml_pipeline.joblib")
    metrics = {"accuracy": accuracy, "confusion_matrix": matrix.tolist(), "classification_report": classification_report(y_test, predictions, output_dict=True)}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    pd.DataFrame({"actual": y_test.to_numpy(), "predicted": predictions}).to_csv(REPORT_DIR / "predictions.csv", index=False)
    print("\nPipeline saved to models/ml_pipeline.joblib")
    print("Metrics saved to reports/metrics.json")
    print("Predictions saved to reports/predictions.csv")

if __name__ == "__main__":
    main()
