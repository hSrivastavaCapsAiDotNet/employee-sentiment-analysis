#!/usr/bin/env python3
"""Create a small, balanced, clearly marked synthetic training dataset."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGINAL_PATH = PROJECT_ROOT / "data" / "original" / "Employee_Sentiment_Data.xlsx"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_training_data.csv"
TEXT_COLUMN = "feedback_text"
LABEL_COLUMN = "sentiment"


SYNTHETIC_EXAMPLES = {
    "Positive": [
        "My team listens to my ideas and values my contributions.",
        "My manager gives clear and useful feedback.",
        "The flexible schedule helps me balance my responsibilities.",
        "Collaboration across departments is smooth and respectful.",
        "The new tools make my daily tasks easier.",
        "The onboarding process was welcoming and well organized.",
        "The recognition program makes employees feel noticed.",
        "Growth opportunities here keep me motivated.",
        "My workload is manageable and the deadlines are realistic.",
        "Team meetings are focused and decisions are communicated clearly.",
        "I am encouraged to take ownership of my work.",
        "The recent training is relevant to my daily role.",
        "Leadership communicates company changes transparently.",
        "My teammates help quickly when I face a blocker.",
        "The office feels inclusive and comfortable.",
        "Our remote work tools are reliable and easy to use.",
        "My goals are clear and connected to the team's priorities.",
        "My manager actively supports my career plan.",
        "The team celebrates achievements fairly.",
        "Customer praise is shared with everyone who contributed.",
        "Sprint planning is organized and gives everyone a voice.",
        "I have the resources I need to do quality work.",
        "The new approval process saves us a lot of time.",
        "I feel comfortable raising concerns with my lead.",
        "The mentoring program has been very helpful.",
        "Our recent release succeeded because the team worked well together.",
        "The employee benefits provide useful support for my family.",
        "Having autonomy over my tasks improves my performance.",
        "Cross-team knowledge sharing has improved our results.",
        "I am proud of the positive impact of our work.",
    ],
    "Negative": [
        "Priorities change frequently without any explanation.",
        "Repeated overtime is leaving the team exhausted.",
        "My manager rarely responds when I need guidance.",
        "My responsibilities are unclear and keep changing.",
        "I receive feedback only when something goes wrong.",
        "Outdated tools are slowing down my work.",
        "Important decisions are made without input from the team.",
        "The promotion criteria seem inconsistent.",
        "We attend too many meetings without useful outcomes.",
        "Staffing shortages are putting too much pressure on everyone.",
        "Poor handoffs between teams keep causing delays.",
        "Several reported issues have not received any action.",
        "It is difficult to take leave without feeling guilty.",
        "Recognition often appears to be based on favoritism.",
        "The training material is too generic to be useful.",
        "Constant interruptions make it hard to complete focused work.",
        "The current deadlines are unrealistic.",
        "There have been no conversations about my career growth.",
        "Different leaders give us conflicting instructions.",
        "The required software crashes several times a day.",
        "Pay decisions are not explained clearly.",
        "The workspace is too noisy for concentrated work.",
        "Remote employees are often left out of important updates.",
        "Process changes are introduced with almost no notice.",
        "People are blamed for mistakes instead of being helped.",
        "Tasks are assigned unevenly across the team.",
        "The onboarding instructions were confusing and incomplete.",
        "The approval process is blocking urgent work.",
        "Reported safety concerns are being ignored.",
        "Missing documentation causes the team to repeat work.",
    ],
    "Neutral": [
        "The weekly team meeting is held on Tuesday.",
        "I submitted my timesheet this morning.",
        "Our group moved to a different floor.",
        "The project uses two-week sprint cycles.",
        "HR sent the annual benefits enrollment notice.",
        "I attended the company town hall.",
        "My manager scheduled my review for next month.",
        "The software update was installed yesterday.",
        "The team has four engineers and one analyst.",
        "The office will be closed for the public holiday.",
        "I completed the employee survey.",
        "The current project deadline is in September.",
        "I work from the office three days each week.",
        "A new colleague will join the team on Monday.",
        "The operations dashboard is updated daily.",
        "The training session lasted one hour.",
        "I submitted a leave request for next Friday.",
        "The department was renamed this quarter.",
        "The client call was moved to the afternoon.",
        "The policy document is available on the intranet.",
        "Our daily stand-up begins at ten o'clock.",
        "I received my project assignment today.",
        "The quarterly results were shared with employees.",
        "The replacement equipment arrived this morning.",
        "My support rotation starts next week.",
        "The unfinished task was moved to the next sprint.",
        "Meeting notes were sent by email.",
        "My system access request is still pending.",
        "The team now reports to the operations department.",
        "My probation period ends this month.",
    ],
}


def normalize_key(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text).strip().casefold()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-data", type=Path, default=DEFAULT_ORIGINAL_PATH)
    parser.add_argument("--sheet", default="Employee_Sentiment_500")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original_path = args.original_data.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not original_path.is_file():
        raise FileNotFoundError(f"Original Excel file not found: {original_path}")

    rows = [
        {TEXT_COLUMN: text, LABEL_COLUMN: label, "source": "synthetic"}
        for label, texts in SYNTHETIC_EXAMPLES.items()
        for text in texts
    ]
    synthetic = pd.DataFrame(rows)
    synthetic["text_key"] = synthetic[TEXT_COLUMN].map(normalize_key)

    counts = synthetic[LABEL_COLUMN].value_counts().sort_index()
    if counts.nunique() != 1:
        raise ValueError(f"Synthetic labels are not balanced: {counts.to_dict()}")
    if synthetic["text_key"].duplicated().any():
        raise ValueError("Synthetic feedback contains duplicate text.")

    original = pd.read_excel(original_path, sheet_name=args.sheet, engine="openpyxl")
    if TEXT_COLUMN not in original.columns:
        raise ValueError(f"Original data is missing {TEXT_COLUMN!r}.")
    original_keys = set(original[TEXT_COLUMN].map(normalize_key))
    overlap = original_keys.intersection(synthetic["text_key"])
    if overlap:
        raise ValueError("A synthetic sentence exactly matches original feedback text.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic.drop(columns="text_key").to_csv(output_path, index=False)

    print("Synthetic data warning:")
    print("  Generated text can add vocabulary, but it can also make results look better")
    print("  than they really are. It must be used only for training, never for testing.")
    print(f"\nSaved: {output_path}")
    print(f"Rows: {len(synthetic)}")
    print("Label counts:")
    print(counts.to_string())
    print("Source value: synthetic")
    print("Exact overlap with original feedback: 0")


if __name__ == "__main__":
    main()
