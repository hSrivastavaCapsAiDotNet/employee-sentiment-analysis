# Original data (kept local)

Put your Excel workbook in this folder, for example:

```text
data/original/Employee_Sentiment_Data.xlsx
```

Excel files in this folder are ignored by Git because employee feedback may contain
private or identifying information. Do not force-add a real employee workbook to a
public repository.

In the notebook, edit `EXCEL_PATH`, `SHEET_NAME`, `TEXT_COLUMN`, and `LABEL_COLUMN` to
match the workbook you want to analyze.
