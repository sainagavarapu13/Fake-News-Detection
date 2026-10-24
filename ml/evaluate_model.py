import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main():
    metrics_path = Path(__file__).resolve().parent / "models" / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError("Metrics file not found. Please train the model first using python ml/train_model.py")

    with open(metrics_path, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    print("Model Metrics")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
