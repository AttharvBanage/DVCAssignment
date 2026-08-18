import os
import joblib
import yaml
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def train():
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    df = pd.read_csv("data/processed.csv")
    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, _, y_train, _ = train_test_split(
        X, y, 
        test_size=params["train"]["test_size"], 
        random_state=params["train"]["random_state"]
    )

    clf = RandomForestClassifier(
        n_estimators=params["model"]["n_estimators"],
        max_depth=params["model"]["max_depth"],
        random_state=params["train"]["random_state"]
    )
    clf.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, "models/model.pkl")
    print("Training completed: models/model.pkl saved.")

if __name__ == "__main__":
    train()