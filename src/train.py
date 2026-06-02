"""
train.py

Purpose
-------
This script trains the baseline phishing email detection model.

The pipeline implemented here follows the methodology described in the
Project Definition Document (PDD):

1. Load the Kaggle phishing email dataset
2. Clean and preprocess the email text
3. Convert text into numerical features using TF-IDF
4. Train a Random Forest classifier
5. Evaluate performance using a held-out validation split
6. Save the trained model and vectorizer for later use

The saved artifacts are later used by:
- the external validation script
- the Streamlit prototype interface
"""

import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


def clean_text(text):
    """
    Basic text preprocessing function.

    This step normalises email content so the machine learning model
    focuses on meaningful words rather than formatting differences.

    Operations performed:
    - Convert text to lowercase
    - Remove punctuation and special characters
    """

    text = str(text).lower()

    # Remove punctuation and non-word characters
    text = re.sub(r"[^\w\s]", "", text)

    return text


print("Loading Kaggle dataset...")
df = pd.read_csv("data/kaggle_train.csv")


# Remove rows where either the email text or label is missing
df = df.dropna(subset=["text_combined", "label"])


print("Cleaning email text...")

# Apply preprocessing function to every email
df["clean_text"] = df["text_combined"].apply(clean_text)


# Features (email text)
X = df["clean_text"]

# Target variable (0 = legitimate, 1 = phishing)
y = df["label"].astype(int)


print("Splitting dataset into training and testing sets...")

# Hold-out validation split
# 80% training / 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("Vectorizing text using TF-IDF...")

"""
TF-IDF (Term Frequency–Inverse Document Frequency)

This converts raw text into numerical features so that the machine learning
model can process the email content.

The vectorizer learns a vocabulary of the most informative words and assigns
weights based on their importance in the dataset.
"""

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

# Learn vocabulary from training data
X_train_vec = vectorizer.fit_transform(X_train)

# Transform test data using the same vocabulary
X_test_vec = vectorizer.transform(X_test)


print("Training Random Forest classifier...")

"""
Random Forest is used as the baseline model because:

- It performs well on text classification tasks
- It is robust to noise in the data
- It requires relatively little hyperparameter tuning
"""

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_vec, y_train)


print("Evaluating model on internal Kaggle test set...")

# Predict labels for the held-out test set
y_pred = model.predict(X_test_vec)

# Generate evaluation metrics
report = classification_report(y_test, y_pred)

print("\n--- KAGGLE INTERNAL VALIDATION REPORT ---")
print(report)


# Ensure output folders exist
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# Save trained model
joblib.dump(model, "models/model.pkl")

# Save vectorizer (required to process new emails later)
joblib.dump(vectorizer, "models/vectorizer.pkl")


# Save evaluation report
with open("results/kaggle_report.txt", "w", encoding="utf-8") as f:
    f.write(report)


print("\nSaved model and evaluation artifacts:")
print("- models/model.pkl")
print("- models/vectorizer.pkl")
print("- results/kaggle_report.txt")