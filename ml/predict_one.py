
"""
ml/predict_one.py

Demonstrates live prediction on one real network flow
using the saved NIDS machine learning pipeline.
"""

import sqlite3
from pathlib import Path

import joblib
import pandas as pd

from ml.data_loader import DROP_COLUMNS

MODEL_PATH = Path("models/nids_pipeline.joblib")
DB_PATH = Path("data/nids_train.db")


def predict_one():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run python -m ml.train first."
        )

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    # Load one actual network flow
    conn = sqlite3.connect(str(DB_PATH))
    try:
        sample = pd.read_sql_query(
            "SELECT * FROM network_flows LIMIT 1",
            conn
        )
    finally:
        conn.close()

    if sample.empty:
        raise ValueError("No network flow records found.")

    # Keep the actual label separate from model input
    actual_label = sample["label"].iloc[0]

    # Apply the same feature selection as training
    feature_df = sample.drop(
        columns=[c for c in DROP_COLUMNS if c in sample.columns]
    )
    X = feature_df.select_dtypes(include=["number"])

    # Load trained pipeline
    model = joblib.load(MODEL_PATH)

    # Predict
    prediction = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]

    predicted_label = "ATTACK" if prediction == 1 else "BENIGN"

    print("\n========== NIDS LIVE PREDICTION ==========")
    print(f"Flow ID:           {sample['flow_id'].iloc[0]}")
    print(f"Actual label:      {actual_label}")
    print(f"Predicted label:   {predicted_label}")
    print(f"Benign probability: {probabilities[0]:.2%}")
    print(f"Attack probability: {probabilities[1]:.2%}")
    print("===========================================")


if __name__ == "__main__":
    predict_one()
