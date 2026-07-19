#!/usr/bin/env python3
"""Predict sentiment for one or more employee feedback sentences."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "employee_sentiment_model.joblib"
DEFAULT_EXAMPLES = [
    "The work environment is supportive",
    "Communication needs improvement",
]


def clean_text(value: object) -> str:
    """Apply the same light cleanup used before model training."""

    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "texts",
        nargs="*",
        help="Feedback text in quotation marks. With no text, two examples are used.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\nRun: python src/train_model.py"
        )

    # joblib/pickle files can run code while loading. Load only this trusted local model.
    artifact = joblib.load(model_path)
    model = artifact["model"] if isinstance(artifact, dict) else artifact
    display_texts = args.texts or DEFAULT_EXAMPLES
    texts = [clean_text(text) for text in display_texts]
    if any(not text for text in texts):
        raise ValueError("Feedback text cannot be empty.")
    predictions = model.predict(texts)
    probabilities = model.predict_proba(texts) if hasattr(model, "predict_proba") else None

    print(f"Loaded model: {model_path}")
    print("Predictions:")
    for index, (text, prediction) in enumerate(
        zip(display_texts, predictions, strict=True)
    ):
        print(f'  "{text}" -> {prediction}')
        if probabilities is not None:
            confidence = float(probabilities[index].max())
            print(f"    Model confidence: {confidence:.1%} (confidence is not certainty)")


if __name__ == "__main__":
    main()
