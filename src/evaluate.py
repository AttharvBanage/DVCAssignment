
import json
import os
import joblib
import yaml
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

def evaluate():
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    df = pd.read_csv("data/processed.csv")
    X = df.drop(columns=["label"])
    y = df["label"]

    _, X_test, _, y_test = train_test_split(
        X, y, 
        test_size=params["train"]["test_size"], 
        random_state=params["train"]["random_state"]
    )

    clf = joblib.load("models/model.pkl")
    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    }

    os.makedirs("metrics", exist_ok=True)
    with open("metrics/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Evaluation completed: metrics/metrics.json saved.")

if __name__ == "__main__":
    evaluate()