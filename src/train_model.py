#!/usr/bin/env python3
"""Train and evaluate a TF-IDF + Logistic Regression sentiment model."""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "original" / "Employee_Sentiment_Data.xlsx"
DEFAULT_SYNTHETIC_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_training_data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "employee_sentiment_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TEXT_COLUMN = "feedback_text"
LABEL_COLUMN = "sentiment"
EXPECTED_LABELS = ["Negative", "Neutral", "Positive"]
RANDOM_STATE = 42
TEST_SIZE = 0.40


def clean_text(value: object) -> str:
    """Do light cleaning: normalize Unicode and collapse repeated whitespace."""

    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def text_key(value: object) -> str:
    """Create a case-insensitive key used only to prevent text leakage."""

    return clean_text(value).casefold()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--sheet", default="Employee_Sentiment_500")
    parser.add_argument("--synthetic-data", type=Path, default=DEFAULT_SYNTHETIC_PATH)
    return parser.parse_args()


def validate_labels(data: pd.DataFrame, name: str) -> None:
    found = set(data[LABEL_COLUMN].unique())
    unexpected = sorted(found.difference(EXPECTED_LABELS))
    missing = sorted(set(EXPECTED_LABELS).difference(found))
    if unexpected or missing:
        raise ValueError(
            f"{name} labels must be exactly {EXPECTED_LABELS}. "
            f"Unexpected: {unexpected}; missing: {missing}"
        )


def load_original(path: Path, sheet: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Original Excel data not found: {path}")
    data = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    required = {TEXT_COLUMN, LABEL_COLUMN}
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Original data is missing columns: {missing_columns}")
    if data[list(required)].isna().any().any():
        raise ValueError("Original text or sentiment labels contain missing values.")

    data = data.copy()
    data[TEXT_COLUMN] = data[TEXT_COLUMN].map(clean_text)
    data[LABEL_COLUMN] = data[LABEL_COLUMN].astype(str).str.strip()
    if data[TEXT_COLUMN].eq("").any():
        raise ValueError("Original data contains empty feedback after cleaning.")
    validate_labels(data, "Original data")

    data["_text_key"] = data[TEXT_COLUMN].map(text_key)
    conflicts = data.groupby("_text_key")[LABEL_COLUMN].nunique()
    if conflicts.gt(1).any():
        raise ValueError("The same feedback text has conflicting sentiment labels.")
    return data


def split_original_by_text(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split unique text groups, so repeated feedback cannot leak across sets."""

    groups = data[["_text_key", LABEL_COLUMN]].drop_duplicates()
    train_groups, test_groups = train_test_split(
        groups,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=groups[LABEL_COLUMN],
    )
    train_keys = set(train_groups["_text_key"])
    test_keys = set(test_groups["_text_key"])
    if train_keys.intersection(test_keys):
        raise AssertionError("Text leakage detected between original train and test sets.")

    train = data[data["_text_key"].isin(train_keys)].copy()
    test = data[data["_text_key"].isin(test_keys)].copy()
    if set(test[LABEL_COLUMN]) != set(EXPECTED_LABELS):
        raise AssertionError("The test set does not contain every sentiment label.")
    return train, test


def load_synthetic(path: Path, original_keys: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Synthetic data not found: {path}\n"
            "Run: python src/generate_synthetic_data.py"
        )
    data = pd.read_csv(path)
    required = {TEXT_COLUMN, LABEL_COLUMN, "source"}
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Synthetic data is missing columns: {missing_columns}")
    if data[list(required)].isna().any().any():
        raise ValueError("Synthetic data contains missing required values.")

    data = data.copy()
    data[TEXT_COLUMN] = data[TEXT_COLUMN].map(clean_text)
    data[LABEL_COLUMN] = data[LABEL_COLUMN].astype(str).str.strip()
    if data[TEXT_COLUMN].eq("").any():
        raise ValueError("Synthetic data contains empty feedback after cleaning.")
    if not data["source"].eq("synthetic").all():
        raise ValueError("Every generated row must have source=synthetic.")
    validate_labels(data, "Synthetic data")
    data["_text_key"] = data[TEXT_COLUMN].map(text_key)
    if data["_text_key"].duplicated().any():
        raise ValueError("Synthetic data contains duplicate feedback text.")
    if original_keys.intersection(data["_text_key"]):
        raise ValueError("Synthetic text overlaps exactly with original feedback.")
    return data


def make_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate(model: Pipeline, test: pd.DataFrame) -> dict[str, object]:
    predictions = model.predict(test[TEXT_COLUMN])
    report_text = classification_report(
        test[LABEL_COLUMN],
        predictions,
        labels=EXPECTED_LABELS,
        digits=3,
        zero_division=0,
    )
    report_dict = classification_report(
        test[LABEL_COLUMN],
        predictions,
        labels=EXPECTED_LABELS,
        output_dict=True,
        zero_division=0,
    )

    unique_test = test.drop_duplicates("_text_key")
    unique_predictions = model.predict(unique_test[TEXT_COLUMN])
    unique_report_text = classification_report(
        unique_test[LABEL_COLUMN],
        unique_predictions,
        labels=EXPECTED_LABELS,
        digits=3,
        zero_division=0,
    )
    unique_report_dict = classification_report(
        unique_test[LABEL_COLUMN],
        unique_predictions,
        labels=EXPECTED_LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "predictions": predictions,
        "accuracy": float(accuracy_score(test[LABEL_COLUMN], predictions)),
        "classification_report_text": report_text,
        "classification_report": report_dict,
        "unique_text_accuracy": float(
            accuracy_score(unique_test[LABEL_COLUMN], unique_predictions)
        ),
        "unique_classification_report_text": unique_report_text,
        "unique_classification_report": unique_report_dict,
        "unique_test_rows": len(unique_test),
        "row_confusion_matrix": confusion_matrix(
            test[LABEL_COLUMN], predictions, labels=EXPECTED_LABELS
        ),
        "unique_confusion_matrix": confusion_matrix(
            unique_test[LABEL_COLUMN], unique_predictions, labels=EXPECTED_LABELS
        ),
    }


def save_confusion_matrix(matrix: object, output_path: Path, subtitle: str) -> None:
    frame = pd.DataFrame(matrix, index=EXPECTED_LABELS, columns=EXPECTED_LABELS)
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(frame, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Employee Sentiment Confusion Matrix\n{subtitle}")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    synthetic_path = args.synthetic_data.expanduser().resolve()

    original = load_original(data_path, args.sheet)
    original_train, original_test = split_original_by_text(original)
    original_keys = set(original["_text_key"])
    synthetic = load_synthetic(synthetic_path, original_keys)

    original_train["source"] = "original"
    original_train["split"] = "train"
    original_test["source"] = "original"
    original_test["split"] = "test"

    synthetic_train = synthetic[[TEXT_COLUMN, LABEL_COLUMN, "source", "_text_key"]].copy()
    combined_train = pd.concat(
        [
            original_train[[TEXT_COLUMN, LABEL_COLUMN, "source", "_text_key"]],
            synthetic_train,
        ],
        ignore_index=True,
    )

    train_keys = set(combined_train["_text_key"])
    test_keys = set(original_test["_text_key"])
    overlap = train_keys.intersection(test_keys)
    if overlap:
        raise AssertionError("Training/test text leakage detected after augmentation.")
    if not original_test["source"].eq("original").all():
        raise AssertionError("Synthetic data was found in the test set.")

    baseline_model = make_pipeline()
    baseline_model.fit(original_train[TEXT_COLUMN], original_train[LABEL_COLUMN])
    baseline_result = evaluate(baseline_model, original_test)

    final_model = make_pipeline()
    final_model.fit(combined_train[TEXT_COLUMN], combined_train[LABEL_COLUMN])
    final_result = evaluate(final_model, original_test)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    original_train.drop(columns="_text_key").to_csv(
        PROCESSED_DIR / "original_train.csv", index=False
    )
    original_test.drop(columns="_text_key").to_csv(
        PROCESSED_DIR / "original_test.csv", index=False
    )
    combined_train.drop(columns="_text_key").to_csv(
        PROCESSED_DIR / "training_combined.csv", index=False
    )

    test_predictions = original_test.drop(columns="_text_key").copy()
    test_predictions["predicted_sentiment"] = final_result["predictions"]
    test_predictions["correct"] = (
        test_predictions[LABEL_COLUMN] == test_predictions["predicted_sentiment"]
    )
    test_predictions.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    model_artifact = {
        "model": final_model,
        "text_column": TEXT_COLUMN,
        "label_column": LABEL_COLUMN,
        "labels": EXPECTED_LABELS,
        "training_rows": len(combined_train),
        "original_training_rows": len(original_train),
        "synthetic_training_rows": len(synthetic_train),
        "random_state": RANDOM_STATE,
    }
    joblib.dump(model_artifact, MODEL_PATH)

    confusion_path = REPORTS_DIR / "confusion_matrix.png"
    row_confusion_path = REPORTS_DIR / "confusion_matrix_row_weighted.png"
    save_confusion_matrix(
        final_result["unique_confusion_matrix"],
        confusion_path,
        f"final model, {final_result['unique_test_rows']} unique original-only test sentences",
    )
    save_confusion_matrix(
        final_result["row_confusion_matrix"],
        row_confusion_path,
        f"secondary view: {len(original_test)} rows containing repeated sentences",
    )

    metrics = {
        "warning": (
            f"The original workbook has only {original['_text_key'].nunique()} unique "
            f"feedback texts. The test set contains {original_test['_text_key'].nunique()} "
            "held-out unique texts, so these metrics are not production proof. "
            "Synthetic workplace phrases may also be semantically similar to held-out "
            "topics even when exact text overlap is zero."
        ),
        "split_method": "Stratified split of unique normalized feedback text groups",
        "test_size_of_unique_groups": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "original_rows": len(original),
        "original_unique_texts": int(original["_text_key"].nunique()),
        "original_training_rows": len(original_train),
        "original_training_unique_texts": int(original_train["_text_key"].nunique()),
        "synthetic_training_rows": len(synthetic_train),
        "combined_training_rows": len(combined_train),
        "combined_training_unique_texts": int(combined_train["_text_key"].nunique()),
        "original_test_rows": len(original_test),
        "original_test_unique_texts": int(original_test["_text_key"].nunique()),
        "exact_text_overlap_between_train_and_test": len(overlap),
        "synthetic_rows_in_test": int(original_test["source"].eq("synthetic").sum()),
        "baseline_original_only": {
            "row_accuracy": baseline_result["accuracy"],
            "unique_text_accuracy": baseline_result["unique_text_accuracy"],
            "unique_text_classification_report": baseline_result[
                "unique_classification_report"
            ],
            "row_weighted_classification_report": baseline_result[
                "classification_report"
            ],
        },
        "final_with_synthetic_training": {
            "row_accuracy": final_result["accuracy"],
            "unique_text_accuracy": final_result["unique_text_accuracy"],
            "unique_text_classification_report": final_result[
                "unique_classification_report"
            ],
            "row_weighted_classification_report": final_result[
                "classification_report"
            ],
        },
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    text_report = (
        "EMPLOYEE SENTIMENT MODEL REPORT\n"
        "================================\n\n"
        f"Original rows: {len(original)}\n"
        f"Original unique feedback texts: {original['_text_key'].nunique()}\n"
        f"Original training rows: {len(original_train)} "
        f"({original_train['_text_key'].nunique()} unique texts)\n"
        f"Synthetic training rows: {len(synthetic_train)}\n"
        f"Original-only test rows: {len(original_test)} "
        f"({original_test['_text_key'].nunique()} unique texts)\n"
        f"Exact train/test text overlap: {len(overlap)}\n"
        "Synthetic rows in test: 0\n\n"
        "BASELINE: ORIGINAL TRAINING DATA ONLY\n"
        f"Row accuracy: {baseline_result['accuracy']:.3f}\n"
        f"Unique-text accuracy: {baseline_result['unique_text_accuracy']:.3f}\n"
        f"Primary classification report ({baseline_result['unique_test_rows']} unique "
        "test sentences):\n"
        f"{baseline_result['unique_classification_report_text']}\n"
        f"Secondary row-weighted report ({len(original_test)} rows with repeated "
        "sentences):\n"
        f"{baseline_result['classification_report_text']}\n"
        "FINAL MODEL: ORIGINAL TRAINING + SYNTHETIC TRAINING DATA\n"
        f"Row accuracy: {final_result['accuracy']:.3f}\n"
        f"Unique-text accuracy: {final_result['unique_text_accuracy']:.3f}\n"
        f"Primary classification report ({final_result['unique_test_rows']} unique "
        "test sentences):\n"
        f"{final_result['unique_classification_report_text']}\n"
        f"Secondary row-weighted report ({len(original_test)} rows with repeated "
        "sentences):\n"
        f"{final_result['classification_report_text']}\n"
        f"CAUTION: The test set has only {final_result['unique_test_rows']} unique "
        "sentences. Treat these metrics as a "
        "learning demonstration, not proof of production performance. Generated "
        "training phrases may share workplace topics with held-out feedback.\n"
    )
    (REPORTS_DIR / "classification_report.txt").write_text(
        text_report, encoding="utf-8"
    )

    print("Data split safety checks")
    print("------------------------")
    print(f"Original rows: {len(original)} ({original['_text_key'].nunique()} unique texts)")
    print(
        f"Original training: {len(original_train)} rows "
        f"({original_train['_text_key'].nunique()} unique texts)"
    )
    print(f"Synthetic training: {len(synthetic_train)} rows (source=synthetic)")
    print(
        f"Original-only test: {len(original_test)} rows "
        f"({original_test['_text_key'].nunique()} unique texts)"
    )
    print(f"Exact train/test text overlap: {len(overlap)}")
    print("Synthetic rows in test: 0")

    print("\nBaseline: original training data only")
    print("-------------------------------------")
    print(f"Accuracy: {baseline_result['accuracy']:.3f}")
    print(f"Unique-text accuracy: {baseline_result['unique_text_accuracy']:.3f}")
    print(f"Primary report ({baseline_result['unique_test_rows']} unique test sentences):")
    print(baseline_result["unique_classification_report_text"])

    print("Final model: original + synthetic training data")
    print("-----------------------------------------------")
    print(f"Accuracy: {final_result['accuracy']:.3f}")
    print(f"Unique-text accuracy: {final_result['unique_text_accuracy']:.3f}")
    print(f"Primary report ({final_result['unique_test_rows']} unique test sentences):")
    print(final_result["unique_classification_report_text"])
    print(
        f"Secondary row-weighted report ({len(original_test)} rows with repeated "
        "sentences):"
    )
    print(final_result["classification_report_text"])
    print(
        f"Caution: the test set has only {final_result['unique_test_rows']} unique "
        "sentences, and generated workplace "
        "phrases can resemble test topics. Results are preliminary."
    )

    print("\nSaved files")
    print("-----------")
    print(f"Model: {MODEL_PATH}")
    print(f"Primary unique-text confusion matrix: {confusion_path}")
    print(f"Secondary row-weighted confusion matrix: {row_confusion_path}")
    print(f"Metrics: {REPORTS_DIR / 'metrics.json'}")
    print(f"Readable report: {REPORTS_DIR / 'classification_report.txt'}")


if __name__ == "__main__":
    main()
