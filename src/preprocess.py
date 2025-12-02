import pandas as pd
from .constants import DATA_DIR

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    df = df.drop(columns=['BlockId', 'Type'])
    df['Label'] = df['Label'].map({'Success': 1, 'Fail': 0})
    return df

def main():
    df = load_data(DATA_DIR / "raw" / "hdfs_subset.csv")
    df = preprocess(df)
    df.to_csv(DATA_DIR / "processed" / "hdfs_processed.csv", index=False)

if __name__ == "__main__":
    main()