"""
inspect_data.py

Purpose
-------
Before building any machine learning model, it is essential to understand the
structure of the datasets being used. This script performs a quick inspection
of both datasets used in the project:

1. Kaggle phishing email dataset (training dataset)
2. Zenodo phishing validation dataset (independent test dataset)

The script prints:
- column names
- sample label values

This helps confirm that the preprocessing and training scripts reference the
correct columns and prevents common errors caused by mismatched column names.

This step is part of the data preparation process described in the project
methodology.
"""

import pandas as pd

# Load Kaggle dataset (used for training and internal validation)
kaggle = pd.read_csv("data/kaggle_train.csv")

# Load Zenodo dataset (used only for external validation)
zenodo = pd.read_csv("data/zenodo_val.csv")


print("\n--- KAGGLE DATASET ---")

# Show column names so we know which fields contain text and labels
print("Columns:", kaggle.columns.tolist())

# Show unique label values to understand how the dataset encodes phishing vs safe emails
print("Label values:", kaggle.iloc[:, -1].unique())


print("\n--- ZENODO DATASET ---")

# Again display column names for the validation dataset
print("Columns:", zenodo.columns.tolist())

# Display label values so we can map them correctly later
print("Label values:", zenodo.iloc[:, -1].unique())
