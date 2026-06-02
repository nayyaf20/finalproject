"""
validate.py

Purpose
-------
This script evaluates the trained phishing detection model on a completely
independent dataset obtained from Zenodo.

This step is extremely important because it tests the model's ability to
generalise to unseen data rather than simply memorising patterns from the
training dataset.

This cross-dataset validation was explicitly proposed in the PDD as a way
to evaluate real-world robustness.
"""

import re
import joblib
import pandas as pd

from sklearn.metrics import classification_report


def clean_text(text):
    """
    Apply the same text preprocessing used during training.

    It is critical that preprocessing is identical to the training stage,
    otherwise the model may receive inconsistent inputs.
    """

    text = str(text).lower()
    text = re.sub(r"[^\w\s]", "", text)

    return text


print("Loading trained model and vectorizer...")

# Load saved artifacts from the training stage
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")


print("Loading Zenodo validation dataset...")

df = pd.read_csv("data/zenodo_val.csv")

# Remove rows with missing values
df = df.dropna(subset=["Email Text", "Email Type"])


print("Cleaning validation email text...")

# Apply same preprocessing
df["clean_text"] = df["Email Text"].apply(clean_text)


"""
The Zenodo dataset uses text labels rather than numeric values.
These must be converted into the same format used during training.
"""

label_map = {
    "Safe Email": 0,
    "Phishing Email": 1
}

df["label"] = df["Email Type"].map(label_map)

df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)


print("Vectorizing validation dataset...")

# Important: use transform() not fit_transform()
# This ensures the model uses the SAME vocabulary learned during training
X_val = vectorizer.transform(df["clean_text"])
y_true = df["label"]


print("Running external validation...")

# Generate predictions
y_pred = model.predict(X_val)

report = classification_report(y_true, y_pred)

print("\n--- ZENODO EXTERNAL VALIDATION REPORT ---")
print(report)


# Save validation results
with open("results/zenodo_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

print("\nSaved:")
print("- results/zenodo_report.txt")