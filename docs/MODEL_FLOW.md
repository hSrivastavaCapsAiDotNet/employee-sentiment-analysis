# Employee Sentiment Analysis: Model Flow

## Purpose of this document

This document explains, in simple language, how the employee sentiment model works
from the moment an Excel workbook is selected until a sentiment prediction is
produced.

The project uses normal machine learning rather than deep learning:

- pandas reads and explores the Excel data;
- TF-IDF converts text into numbers;
- Logistic Regression learns sentiment patterns;
- joblib saves and reloads the trained pipeline.

The model classifies feedback as **Positive**, **Negative**, or **Neutral**. It does
not use TensorFlow, Keras, GloVe, or an external embedding file.

## Model at a glance

| Item | Project choice |
|---|---|
| Input | Employee feedback text |
| Output | Positive, Negative, or Neutral |
| Text representation | TF-IDF words and two-word phrases |
| Classifier | Logistic Regression |
| Evaluation data | Original feedback only |
| Saved format | Complete scikit-learn pipeline in a joblib file |
| Deep learning | Not used |

## Complete flow

```mermaid
flowchart TD
    A[Select an Excel workbook] --> B[Load a sheet with pandas]
    B --> C[Inspect columns and perform EDA]
    C --> D[Validate feedback_text and sentiment]
    D --> E[Lightly clean the text]
    E --> F[Group identical normalized feedback]
    F --> G[Split original groups into training and test data]
    G --> H[Keep original test data separate]
    G --> I[Original training data]
    J[Optional synthetic examples marked source=synthetic] --> K[Add to training only]
    I --> K
    K --> L[Fit TF-IDF on training text only]
    L --> M[Train Logistic Regression]
    M --> N[Evaluate on original-only test data]
    N --> O[Accuracy, classification report, confusion matrix]
    M --> P[Save TF-IDF and classifier with joblib]
    P --> Q[Load model and predict new feedback]
```

## Required data

The minimum worksheet needs two columns:

| Column | Meaning | Used by the model? |
|---|---|---|
| `feedback_text` | Written employee feedback | Yes, this is the input |
| `sentiment` | Correct sentiment label | Yes, this is the answer used during training |

These columns are optional:

| Column | Purpose |
|---|---|
| `employee_id` | Identification or local analysis |
| `department` | Optional pandas EDA by department |
| `project_name` | Optional pandas EDA by project |

The classifier itself uses only `feedback_text`. Employee IDs, departments, and
project names are not passed to TF-IDF or Logistic Regression.

## Step 1: Select and read the Excel workbook

The notebook lets the user configure the file, sheet, and columns:

```python
EXCEL_PATH = Path("data/original/Employee_Sentiment_Data.xlsx")
SHEET_NAME = "Employee_Sentiment_500"
TEXT_COLUMN = "feedback_text"
LABEL_COLUMN = "sentiment"
```

pandas reads the selected sheet:

```python
data = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME, engine="openpyxl")
```

This operation reads the workbook. It does not overwrite or modify the Excel file.

## Step 2: Perform exploratory data analysis

Exploratory data analysis, usually called EDA, helps a person understand the data
before training a model.

The notebook examines:

- row and column counts;
- column names and data types;
- missing values;
- complete duplicate rows;
- unique feedback counts;
- Positive, Negative, and Neutral label counts;
- feedback length in words;
- optional sentiment counts by department and project.

EDA does not train the model. It helps identify data-quality problems first.

Raw employee feedback is hidden in the notebook preview by default. Set
`SHOW_RAW_TEXT = True` only during approved private analysis.

## Step 3: Clean the feedback lightly

The cleaning function performs only safe, small changes:

- normalize Unicode characters;
- remove spaces at the beginning and end;
- replace repeated whitespace with one space;
- keep punctuation and important meaning-bearing words.

For example:

```text
Before: "  Communication   needs improvement. "
After:  "Communication needs improvement."
```

The project does not aggressively remove words. Negation words such as `not`, `no`,
and `never` can change sentiment and should be preserved.

## Step 4: Create a duplicate-safe train/test split

Training and testing have different purposes:

- **Training data** teaches the model.
- **Test data** checks the model after training.

If the same sentence appears in both sets, the test score can be misleading because
the model has effectively seen the test sentence already.

The project creates a normalized key for every feedback sentence:

```python
text_key = cleaned_text.casefold()
```

It splits unique text groups rather than individual rows. Every copy of one sentence
stays entirely in training or entirely in testing.

```mermaid
flowchart LR
    A[Original feedback rows] --> B[Create normalized text keys]
    B --> C[Unique text groups]
    C --> D[Training groups]
    C --> E[Test groups]
    D --> F[All copies of training sentences]
    E --> G[All copies of test sentences]
```

The project checks that exact normalized train/test text overlap is zero.

## Step 5: Add synthetic data only to training

Synthetic data is generated feedback written to add vocabulary that may be missing
from a small dataset. Every generated row is clearly marked:

```text
source = synthetic
```

The correct order is:

```text
Split original data first
        ↓
Freeze the original-only test set
        ↓
Load synthetic examples
        ↓
Add synthetic examples to training only
```

Synthetic rows never enter the test set. The scripts also reject exact overlap
between generated text and original feedback.

Generated text can help, but it can also be too simple or too similar to workplace
topics in the test data. It does not replace unique, real, carefully labeled feedback.

The notebook keeps synthetic augmentation off by default:

```python
USE_SYNTHETIC = False
```

The command-line training workflow generates and uses a balanced file containing 30
Positive, 30 Negative, and 30 Neutral examples.

## Step 6: Convert text into TF-IDF numbers

A computer cannot calculate directly with sentences. TF-IDF converts each sentence
into a row of numbers.

- **TF**, or term frequency, measures how much a word appears in a sentence.
- **IDF**, or inverse document frequency, reduces the importance of words found
  almost everywhere and increases the importance of more distinctive words.

Think of TF-IDF as a highlighter. A common word receives a weak highlight. An
informative phrase such as `unrealistic deadlines` receives a stronger highlight.

The project learns individual words and two-word phrases:

```python
TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    sublinear_tf=True,
)
```

Conceptually, this feedback:

```text
The work environment is supportive
```

might become a numeric representation like:

```text
environment = 0.35
supportive  = 0.82
unfair      = 0.00
```

The exact vocabulary and numbers are learned from training text only. The test set
does not teach TF-IDF anything.

## Step 7: Train Logistic Regression

Logistic Regression receives:

```text
TF-IDF numbers + correct training labels
```

It learns weights connecting words and phrases with each sentiment class.

Conceptually, it may learn patterns such as:

```text
supportive          → stronger Positive score
needs improvement   → stronger Negative score
scheduled meeting   → stronger Neutral score
```

The real decision uses many learned weights together rather than relying on one
keyword.

The classifier uses balanced class weights:

```python
LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
)
```

Balanced weights reduce the chance that the largest sentiment class dominates the
smaller classes.

## Step 8: Evaluate on original-only test data

The trained model predicts sentiment for the held-out original feedback. Its answers
are compared with the known labels.

The project reports:

- **Accuracy:** the fraction of predictions that are correct.
- **Precision:** when the model predicts a label, how often it is correct.
- **Recall:** how many real examples of a label the model finds.
- **F1-score:** a balance between precision and recall.
- **Confusion matrix:** a table comparing real labels with predicted labels.

In a confusion matrix, rows are real labels and columns are predictions. Values on
the diagonal are correct predictions.

The primary evaluation uses one row per unique held-out feedback sentence. A
secondary row-weighted report includes repeated copies and is clearly labelled as
secondary.

## Development dataset results

The workbook used during development contained 500 rows but only 15 unique feedback
sentences. The grouped split produced:

| Split | Rows | Unique text groups |
|---|---:|---:|
| Original training | 306 | 9 |
| Original test | 194 | 6 |
| Synthetic training | 90 | 90 |
| Combined final training | 396 | 99 total training texts |

Results on the same original-only test set were:

| Evaluation | Original-only baseline | Final model with synthetic training |
|---|---:|---:|
| Unique-text accuracy | 50.0% | 83.3% |
| Secondary repeated-row accuracy | 57.2% | 85.6% |
| Final unique-text macro F1 | — | 0.822 |

The final model correctly classified five of six unique test sentences. Six examples
are far too few to prove real-world performance. These metrics demonstrate the
workflow; they are not production evidence.

## Step 9: Save the complete model pipeline

The project saves TF-IDF and Logistic Regression together:

```text
TF-IDF vectorizer
        +
Logistic Regression classifier
        ↓
employee_sentiment_model.joblib
```

Saving both pieces is important because new feedback must use the same vocabulary and
TF-IDF settings learned during training.

Only load joblib files from trusted sources. Like pickle files, an unknown joblib file
can run code when loaded.

## Step 10: Predict new feedback

Prediction uses the trained pipeline but does not train it again:

```mermaid
flowchart LR
    A[New feedback] --> B[Light text cleaning]
    B --> C[Saved TF-IDF transformation]
    C --> D[Saved Logistic Regression weights]
    D --> E[Positive, Negative, and Neutral scores]
    E --> F[Label with the highest score]
```

Examples:

```text
"The work environment is supportive" → Positive
"Communication needs improvement" → Negative
```

The model can display a numeric confidence, but confidence is not a guarantee that a
prediction is correct.

## Training flow compared with prediction flow

| Training | Prediction |
|---|---|
| Requires feedback and correct labels | Requires only new feedback |
| Learns TF-IDF vocabulary | Reuses saved vocabulary |
| Learns classifier weights | Reuses saved weights |
| Uses training rows only | Does not change the model |
| Saves a model artifact | Returns a sentiment label |

## How to run the notebook with another Excel file

### 1. Clone the repository

```bash
git clone https://github.com/SrivastavaHarsit/employee-sentiment-analysis.git
cd employee-sentiment-analysis
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the required packages

```bash
python -m pip install -r requirements.txt
```

### 4. Add an approved workbook

Place the `.xlsx` file inside:

```text
data/original/
```

Excel files are ignored by Git to prevent accidental publication.

### 5. Open JupyterLab

```bash
jupyter lab
```

Open `notebooks/employee_sentiment_analysis.ipynb`, update the configuration near the
top, and run cells from top to bottom with **Shift+Enter**.

## Command-line workflow

For the expected Positive, Negative, and Neutral labels, the same workflow can run
from the terminal:

```bash
python src/inspect_data.py
python src/generate_synthetic_data.py
python src/train_model.py
python src/predict.py
```

## Important privacy rules

- Do not commit real employee workbooks without authorization and anonymization.
- Clear notebook outputs before committing; outputs may contain employee-derived
  values, charts, file paths, or feedback.
- Review processed CSV and prediction files before sharing them.
- Do not publish a trained model unless its training data is approved for that use.
- Report the number of unique test sentences with every model score.

The repository's `.gitignore` keeps workbooks, processed rows, trained models,
generated reports, virtual environments, caches, and notebook checkpoints local.

## File map

| File | Purpose |
|---|---|
| `notebooks/employee_sentiment_analysis.ipynb` | Guided EDA, training, evaluation, and prediction |
| `src/inspect_data.py` | Read-only workbook inspection |
| `src/generate_synthetic_data.py` | Creates the separate generated training file |
| `src/train_model.py` | Leakage-safe training and evaluation |
| `src/predict.py` | Loads the saved pipeline and predicts new feedback |
| `requirements.txt` | Required Python packages |

## Short glossary

| Term | Simple meaning |
|---|---|
| NLP | Using computers to work with human language |
| EDA | Exploring data before building a model |
| Feature | A numeric value used by the model |
| TF-IDF | A method for converting useful words and phrases into numbers |
| Classifier | A model that chooses a category or label |
| Training set | Examples used to teach the model |
| Test set | Separate examples used to check the model |
| Data leakage | Accidentally allowing test information to influence training |
| Synthetic data | Generated examples rather than original real-world examples |
| Pipeline | Connected processing steps saved and run together |

## Main takeaway

The project follows a simple but careful pattern:

```text
Understand the data
    → prevent duplicate leakage
    → transform training text with TF-IDF
    → train Logistic Regression
    → test on separate original feedback
    → save and reuse the complete pipeline
```

The code is intentionally simple. For better real-world accuracy, the most valuable
next step is collecting more unique, representative, carefully labeled employee
feedback—not generating hundreds of near-duplicate sentences.
