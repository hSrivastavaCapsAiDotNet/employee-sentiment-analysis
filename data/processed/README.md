# Processed data

Running the project creates these auditable files here:

- `synthetic_training_data.csv`: generated examples marked `source=synthetic`
- `original_train.csv`: original rows assigned to training
- `original_test.csv`: untouched original-only evaluation rows
- `training_combined.csv`: original training rows plus synthetic training rows

The test file is never combined with generated data.

Processed CSV files are ignored by Git because they can contain original employee
feedback. They are recreated locally whenever training runs.
