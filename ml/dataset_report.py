from functools import lru_cache
from pathlib import Path

import pandas as pd

DATASET_PATH = Path(__file__).resolve().parent / "dataset" / "train.csv"
FALLBACK_DATASET_PATH = Path(__file__).resolve().parents[1] / "dataset" / "train.csv"
CHUNK_SIZE = 50000


def build_dataset_summary(frame, dataset_path):
    row_count = int(len(frame))
    label_counts = frame["label"].value_counts(dropna=False).to_dict() if "label" in frame.columns else {}
    labels = {str(label): int(count) for label, count in label_counts.items()}
    return {
        "file_name": Path(dataset_path).name,
        "record_count": row_count,
        "columns": list(frame.columns),
        "missing_by_column": {str(key): int(value) for key, value in frame.isna().sum().items()},
        "missing_total": int(frame.isna().sum().sum()),
        "duplicate_content": int(frame.duplicated(subset=[column for column in ("title", "text") if column in frame.columns]).sum())
        if {"title", "text"}.issubset(frame.columns) else int(frame.duplicated().sum()),
        "label_distribution": labels,
        "valid_labels": "label" in frame.columns and set(frame["label"].dropna().unique()).issubset({0, 1}),
    }


@lru_cache(maxsize=1)
def get_dataset_summary():
    path = DATASET_PATH if DATASET_PATH.exists() else FALLBACK_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError("Training dataset was not found.")

    columns = list(pd.read_csv(path, nrows=0).columns)
    missing_by_column = {column: 0 for column in columns}
    label_counts = {}
    seen_content = set()
    records = 0
    duplicates = 0

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
        records += len(chunk)
        for column, count in chunk.isna().sum().items():
            missing_by_column[column] += int(count)
        if "label" in chunk.columns:
            for label, count in chunk["label"].value_counts(dropna=False).items():
                label_counts[str(label)] = label_counts.get(str(label), 0) + int(count)

        content_columns = [column for column in ("title", "text") if column in chunk.columns]
        if content_columns:
            fingerprints = pd.util.hash_pandas_object(chunk[content_columns].fillna(""), index=False)
            duplicates += int(fingerprints.duplicated().sum())
            duplicates += int(fingerprints.isin(seen_content).sum())
            seen_content.update(int(value) for value in fingerprints)

    try:
        valid_labels = set(int(label) for label in label_counts if label != "nan").issubset({0, 1})
    except ValueError:
        valid_labels = False

    return {
        "file_name": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 1),
        "record_count": records,
        "columns": columns,
        "missing_by_column": missing_by_column,
        "missing_total": sum(missing_by_column.values()),
        "duplicate_content": duplicates,
        "label_distribution": label_counts,
        "valid_labels": valid_labels,
    }