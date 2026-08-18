import pandas as pd

def preprocess():
    df = pd.read_csv("data/dataset.csv")
    # Clean/standardize target column name
    df.rename(columns={"species": "label"}, inplace=True)
    df.to_csv("data/processed.csv", index=False)
    print("Preprocessing completed: data/processed.csv created.")

if __name__ == "__main__":
    preprocess()