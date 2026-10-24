from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["id", "title", "text", "label"]
DATASET_PATH = Path(__file__).resolve().parent / "dataset" / "train.csv"


def validate_dataset(df):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    valid_labels = set(df["label"].dropna().unique())
    if not valid_labels.issubset({0, 1}):
        raise ValueError(f"Unexpected labels found in the dataset: {sorted(valid_labels)}. Expected only 0 and 1.")


def display_dataset_summary(df):
    print("Dataset Shape:", df.shape)
    print("\nColumns:", list(df.columns))
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index())

    fake_count = int((df["label"] == 0).sum())
    real_count = int((df["label"] == 1).sum())
    print(f"\nFake count: {fake_count}")
    print(f"Real count: {real_count}")


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    print(f"Loading dataset from: {DATASET_PATH}")
    display_dataset_summary(df)
    validate_dataset(df)
    print("\nDataset validation successful. Required columns and expected labels are present.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Dataset validation failed: {exc}")
        raise SystemExit(1)
