#!/usr/bin/env python3
"""Inspect the employee sentiment workbook without changing it."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "original" / "Employee_Sentiment_Data.xlsx"
TEXT_COLUMN = "feedback_text"
LABEL_COLUMN = "sentiment"


def normalize_text(value: object) -> str:
    """Normalize only Unicode and repeated whitespace for safe comparisons."""

    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read and summarize the Excel workbook. This script never writes to it."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Excel file to inspect (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--sheet",
        default="Employee_Sentiment_500",
        help="Sheet to inspect (default: Employee_Sentiment_500)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Excel file not found: {data_path}")

    workbook = pd.ExcelFile(data_path, engine="openpyxl")
    print(f"File: {data_path}")
    print(f"Sheet names: {workbook.sheet_names}")
    if args.sheet not in workbook.sheet_names:
        raise ValueError(
            f"Sheet {args.sheet!r} was not found. Available sheets: {workbook.sheet_names}"
        )

    data = pd.read_excel(data_path, sheet_name=args.sheet, engine="openpyxl")
    print(f"Selected sheet: {args.sheet}")
    print(f"Rows: {len(data)}")
    print(f"Columns: {list(data.columns)}")

    required = {TEXT_COLUMN, LABEL_COLUMN}
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    print(f"Text/input column: {TEXT_COLUMN}")
    print(f"Sentiment/label column: {LABEL_COLUMN}")
    print("\nLabel counts:")
    print(data[LABEL_COLUMN].value_counts(dropna=False).to_string())
    print("\nMissing values by column:")
    print(data.isna().sum().to_string())
    print(f"\nExact full-row duplicates: {int(data.duplicated().sum())}")

    normalized_text = data[TEXT_COLUMN].map(normalize_text).str.casefold()
    unique_texts = int(normalized_text.nunique(dropna=False))
    repeated_rows = len(data) - unique_texts
    print(f"Unique feedback texts: {unique_texts}")
    print(f"Repeated feedback rows beyond the first copy: {repeated_rows}")

    check = pd.DataFrame(
        {"text_key": normalized_text, LABEL_COLUMN: data[LABEL_COLUMN].astype(str).str.strip()}
    )
    conflicts = check.groupby("text_key")[LABEL_COLUMN].nunique().gt(1).sum()
    print(f"Feedback texts with conflicting labels: {int(conflicts)}")

    print("\nFirst five rows:")
    print(data.head().to_string(index=False))

    if repeated_rows:
        print(
            "\nImportant: repeated feedback text must not appear in both training and "
            "test data. The training script groups identical text before splitting."
        )


if __name__ == "__main__":
    main()
