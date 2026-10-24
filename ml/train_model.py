import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from ml.preprocess import preprocess_text

DATA_PATH = Path(__file__).resolve().parent / "dataset" / "train.csv"
MODELS_PATH = Path(__file__).resolve().parent / "models"
REPORTS_PATH = Path(__file__).resolve().parent / "reports"
REQUIRED_COLUMNS = ["id", "title", "text", "label"]


def validate_dataset(df):
    if df.empty:
        raise ValueError("Dataset is empty. Please provide a valid training dataset.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    unique_labels = set(df["label"].dropna().unique())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"Unexpected labels found in the dataset: {sorted(unique_labels)}. Expected only 0 and 1.")


def prepare_features(df):
    data = df.copy()
    for column in ["title", "text"]:
        data[column] = data[column].fillna("")

    data["content"] = data["title"].astype(str).str.strip() + " " + data["text"].astype(str).str.strip()
    data = data.drop_duplicates(subset=["title", "text"], keep="first").reset_index(drop=True)
    data["content"] = data["content"].apply(preprocess_text)
    data["label"] = pd.to_numeric(data["label"], errors="raise")
    return data["content"], data["label"]


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    return {
        "model": name,
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "classification_report": classification_report(y_test, predictions, target_names=["Fake", "Real"], output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "predictions": predictions,
    }


def save_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", linewidths=0.5,
                xticklabels=["Fake", "Real"], yticklabels=["True Fake", "True Real"])
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plot_path = REPORTS_PATH / "confusion_matrix.png"
    plt.savefig(plot_path)
    plt.close()


def save_model_comparison_chart(results):
    model_names = [item["model"] for item in results]
    accuracy = [item["accuracy"] for item in results]
    precision = [item["precision"] for item in results]
    recall = [item["recall"] for item in results]
    f1 = [item["f1_score"] for item in results]

    x = list(range(len(model_names)))
    width = 0.18

    plt.figure(figsize=(10, 6))
    plt.bar(x, accuracy, width=width, label="Accuracy")
    plt.bar([i + width for i in x], precision, width=width, label="Precision")
    plt.bar([i + 2 * width for i in x], recall, width=width, label="Recall")
    plt.bar([i + 3 * width for i in x], f1, width=width, label="F1")
    plt.xticks([i + width * 1.5 for i in x], model_names)
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / "model_comparison.png")
    plt.close()


def save_metrics_json(results, best_model_name):
    metrics = {
        "best_model": best_model_name,
        "results": [
            {
                "model": item["model"],
                "accuracy": item["accuracy"],
                "precision": item["precision"],
                "recall": item["recall"],
                "f1_score": item["f1_score"],
            }
            for item in results
        ],
    }

    with open(MODELS_PATH / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def main():
    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}.")

    df = pd.read_csv(DATA_PATH)
    validate_dataset(df)

    df = df.copy()
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df = df.drop_duplicates(subset=["title", "text"], keep="first").reset_index(drop=True)

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        result = evaluate_model(name, model, X_test_tfidf, y_test)
        results.append(result)
        save_confusion_matrix(y_test, result["predictions"], name)

    save_model_comparison_chart(results)

    best_model_name = max(results, key=lambda item: item["f1_score"])["model"]
    selected_model = models[best_model_name]

    if best_model_name == "Linear SVM":
        calibrated_model = CalibratedClassifierCV(estimator=LinearSVC(), method="sigmoid", cv=3)
        calibrated_model.fit(X_train_tfidf, y_train)
        selected_model = calibrated_model

    model_metadata = {
        "best_model": best_model_name,
        "trained_at": pd.Timestamp.now().isoformat(),
        "label_mapping": {"0": "FAKE", "1": "REAL"},
        "dataset_path": str(DATA_PATH),
        "model_type": type(selected_model).__name__,
    }

    joblib.dump(selected_model, MODELS_PATH / "best_model.pkl")
    joblib.dump(vectorizer, MODELS_PATH / "tfidf_vectorizer.pkl")
    joblib.dump(model_metadata, MODELS_PATH / "model_metadata.pkl")
    save_metrics_json(results, best_model_name)

    print("Training complete.")
    print("Best model selected:", best_model_name)
    for item in results:
        print(f"{item['model']}: Accuracy={item['accuracy']}, Precision={item['precision']}, Recall={item['recall']}, F1={item['f1_score']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Training failed: {exc}")
        raise SystemExit(1)
