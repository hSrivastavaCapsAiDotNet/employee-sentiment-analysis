# Employee Sentiment Analysis

A beginner-friendly, classic machine-learning NLP project for exploring employee
feedback stored in Excel and classifying it as **Positive**, **Negative**, or
**Neutral**.

The repository includes both a guided Jupyter notebook and reusable Python scripts.
It uses pandas, TF-IDF, and Logistic Regression. It does **not** use the old IMDB
notebook, TensorFlow, Keras, deep learning, GloVe, or downloaded embedding files.

## Documentation

- [How the model works: complete flow](docs/MODEL_FLOW.md)
- [Guided Jupyter notebook](notebooks/employee_sentiment_analysis.ipynb)

## Privacy first

Employee feedback can contain names, IDs, workplace concerns, or other private
information. The Git configuration intentionally excludes:

- Excel workbooks in `data/original/`
- processed CSV files
- trained joblib models
- generated predictions, metrics, and plots

Those files stay on the local computer and can be recreated. The notebook itself is
shared without cell output. Before every GitHub commit, clear notebook outputs and
check `git status` to ensure no employee data is included.

## Quick start with JupyterLab

### 1. Download or clone the repository

After the project has a GitHub URL, use:

```bash
git clone https://github.com/SrivastavaHarsit/employee-sentiment-analysis.git
cd employee-sentiment-analysis
```

If the folder is already on your computer, enter it directly:

```bash
cd employee-sentiment-analysis
```

### 2. Create an isolated Python environment

```bash
python3 -m venv .venv
```

A virtual environment is a private box for this project's Python packages. It keeps
them separate from other projects.

### 3. Activate the environment

```bash
source .venv/bin/activate
```

The terminal will normally show `(.venv)` at the start of the prompt.

### 4. Install the required packages

```bash
python -m pip install -r requirements.txt
```

This installs pandas, openpyxl, scikit-learn, matplotlib, seaborn, joblib, and
JupyterLab.

### 5. Add a workbook without committing it

Copy or upload the Excel file into `data/original/`. For example:

```text
data/original/Employee_Sentiment_Data.xlsx
```

JupyterLab also has an **Upload Files** button in its file browser. Excel files in
this directory are ignored by Git.

### 6. Start JupyterLab

```bash
jupyter lab
```

Open `notebooks/employee_sentiment_analysis.ipynb`. At the top of the notebook, set:

```python
EXCEL_PATH = Path("data/original/Employee_Sentiment_Data.xlsx")
SHEET_NAME = "Employee_Sentiment_500"
TEXT_COLUMN = "feedback_text"
LABEL_COLUMN = "sentiment"
```

Change those values when another workbook uses a different filename, sheet, or
column names. Run cells from top to bottom with **Shift+Enter**.

### 7. Stop when finished

In the terminal running JupyterLab, press **Ctrl+C**. Then leave the environment:

```bash
deactivate
```

## What the notebook teaches

The notebook walks through these steps in plain language:

1. choose a local Excel file or use the optional Google Colab upload cell;
2. list workbook sheet names and load one sheet with pandas;
3. inspect columns, sample rows, data types, missing values, and duplicates;
4. plot label counts and text-length distributions;
5. optionally compare sentiment by department or project;
6. clean Unicode and repeated spaces without removing useful negation words;
7. split by unique feedback text so exact duplicates cannot cross train/test;
8. optionally add a clearly marked synthetic CSV to training only;
9. convert text into TF-IDF numbers;
10. train Logistic Regression;
11. evaluate unique held-out text as the primary result;
12. save a local model and predict new feedback.

## Why text must become numbers

A machine-learning model learns from examples containing feedback and its correct
sentiment. Computers cannot directly calculate with sentences, so the text must first
be represented as numbers.

### TF-IDF in simple words

TF-IDF creates a numeric importance score for each word and short phrase:

- **TF (term frequency)** asks how much a word appears in a sentence.
- **IDF (inverse document frequency)** lowers the importance of words found almost
  everywhere and raises the importance of more distinctive words.

Think of it as a highlighter. A very common word gets a weak highlight. A useful
phrase such as "unrealistic deadlines" gets a stronger highlight. Logistic Regression
learns how those highlighted patterns relate to sentiment labels.

### Why GloVe is unnecessary

GloVe requires a separate, often large embedding download. TF-IDF learns its
vocabulary directly from the training text and is fast, understandable, and suitable
for a small beginner project. No embedding file is needed.

## Important split and evaluation rules

A normal random row split can be misleading when the same feedback sentence occurs
more than once. The project creates a normalized key for each sentence and splits
those unique text groups. Every copy of one sentence stays entirely in training or
entirely in testing.

The original workbook used during development had 500 rows but only 15 unique
sentences. Therefore:

- the development split used nine unique original texts for training;
- six unique original texts were kept for testing;
- the primary score was calculated on those six independent texts;
- repeated-row results were reported only as a secondary view.

Six independent test examples are far too few to prove production quality. More
unique, real, carefully labeled employee feedback is the best future improvement.

## Synthetic data warning

Generated examples can add missing vocabulary, but they can also be overly neat and
make results appear stronger than they really are. They do not replace real feedback.

The project enforces these rules:

- generated rows are saved separately;
- every generated row has `source=synthetic`;
- original data is split before generated rows are loaded;
- generated rows are combined only with training;
- the test set contains original rows only;
- exact train/test text overlap must be zero.

The notebook keeps synthetic augmentation off by default. Enable it only after
reviewing the generated file and confirming that its labels match the workbook.

## Command-line workflow

The notebook is the easiest learning path, but the scripts provide a repeatable
terminal workflow for workbooks with the expected columns:

```bash
python src/inspect_data.py
python src/generate_synthetic_data.py
python src/train_model.py
python src/predict.py
```

You can supply alternative paths and sheet names:

```bash
python src/inspect_data.py --data data/original/Another_File.xlsx --sheet Feedback
python src/generate_synthetic_data.py --original-data data/original/Another_File.xlsx --sheet Feedback
python src/train_model.py --data data/original/Another_File.xlsx --sheet Feedback
```

For a prediction:

```bash
python src/predict.py "The work environment is supportive"
```

## Project structure

```text
employee-sentiment-analysis/
├── data/
│   ├── original/               # local Excel files; ignored by Git
│   └── processed/              # generated CSV files; ignored by Git
├── models/                     # generated joblib models; ignored by Git
├── notebooks/
│   └── employee_sentiment_analysis.ipynb
├── reports/                    # generated metrics and plots; ignored by Git
├── src/
│   ├── inspect_data.py
│   ├── generate_synthetic_data.py
│   ├── train_model.py
│   └── predict.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Sharing notebook changes safely

Before committing a notebook:

1. choose **Kernel > Restart Kernel and Clear Outputs of All Cells**;
2. save the notebook;
3. run `git status --short`;
4. verify that no Excel, processed CSV, model, or report is listed;
5. review the notebook diff before pushing.

You can also clear outputs from the terminal:

```bash
jupyter nbconvert --ClearOutputPreprocessor.enabled=True --inplace notebooks/employee_sentiment_analysis.ipynb
```

## Common problems

If a package is missing, activate the environment and reinstall requirements:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If pandas reports that a sheet does not exist, run the notebook's sheet-listing cell
and copy the exact sheet name into `SHEET_NAME`.

If required columns are missing, update `TEXT_COLUMN` and `LABEL_COLUMN` in the
configuration cell. The model does not require employee ID, department, or project
columns, although the notebook uses department and project for optional EDA when they
are available.

Only load a joblib model created by a trusted source. Joblib files from untrusted
sources can be unsafe.
