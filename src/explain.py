"""
explain.py

Purpose
-------
This script implements the Explainable AI (XAI) component of the project
using LIME (Local Interpretable Model-Agnostic Explanations).

While the phishing detection model can produce accurate predictions, machine
learning models are often criticised for acting as "black boxes". This means
they can classify an email as phishing or legitimate, but they do not explain
why that decision was made.

To address this limitation, the project integrates LIME to highlight the
specific words within an email that influenced the model's decision.

This script generates explanations for four useful cases:

1. True Positive  – phishing email correctly classified as phishing
2. True Negative  – legitimate email correctly classified as legitimate
3. False Positive – legitimate email incorrectly flagged as phishing
4. False Negative – phishing email incorrectly classified as legitimate

These cases are important because they allow us to inspect both the strengths
and weaknesses of the model.

The resulting explanations are saved as HTML files which can later be:
- reviewed manually
- included in the final project submission
- integrated into the Streamlit prototype interface
"""

import os
import re
import joblib
import pandas as pd

from lime.lime_text import LimeTextExplainer


def clean_text(text):
    """
    Basic preprocessing function.

    It is extremely important that the same preprocessing used during
    model training is also used during explanation generation.

    If preprocessing changes, the vectorized representation of the text
    may change, which would invalidate the model's predictions.

    The function therefore performs the same operations used earlier:
    - convert text to lowercase
    - remove punctuation and special characters
    """

    text = str(text).lower()
    text = re.sub(r"[^\w\s]", "", text)

    return text


print("Loading trained model and vectorizer...")

# Load the trained model from disk
model = joblib.load("models/model.pkl")

# Load the TF-IDF vectorizer used during training
vectorizer = joblib.load("models/vectorizer.pkl")


print("Loading Zenodo validation dataset...")

# The Zenodo dataset is used here because it was not used during training.
# This helps ensure the explanations are based on truly unseen data.
df = pd.read_csv("data/zenodo_val.csv")


# Remove rows with missing values to avoid processing errors
df = df.dropna(subset=["Email Text", "Email Type"]).copy()


print("Applying text preprocessing...")

# Apply the same preprocessing pipeline used during training
df["clean_text"] = df["Email Text"].apply(clean_text)


"""
The Zenodo dataset uses text labels rather than numeric labels.
To ensure compatibility with the trained model we convert them into
numeric form.

Safe Email      → 0
Phishing Email  → 1
"""

label_map = {
    "Safe Email": 0,
    "Phishing Email": 1
}

df["label"] = df["Email Type"].map(label_map)

# Remove any rows that could not be mapped
df = df.dropna(subset=["label"]).copy()

# Ensure labels are integers
df["label"] = df["label"].astype(int)


def predict_proba_for_lime(texts):
    """
    Helper function required by LIME.

    LIME needs a function that accepts raw text inputs and returns
    prediction probabilities for each class.

    Because our model expects TF-IDF features rather than raw text,
    we must replicate the full preprocessing pipeline here.

    Steps performed:
    1. Clean incoming texts
    2. Transform them using the saved TF-IDF vectorizer
    3. Return probability predictions from the trained model
    """

    cleaned = [clean_text(text) for text in texts]

    transformed = vectorizer.transform(cleaned)

    return model.predict_proba(transformed)


print("Generating predictions for Zenodo dataset...")

# Generate predictions using the trained model
df["pred"] = model.predict(vectorizer.transform(df["clean_text"]))


# Create folder for saving explanation outputs
os.makedirs("results/lime_samples", exist_ok=True)


"""
Define the four cases we want to analyse.

These categories help us understand the model's behaviour:

True Positive
    The model correctly identifies phishing emails.

True Negative
    The model correctly recognises legitimate emails.

False Positive
    Legitimate email incorrectly flagged as phishing.

False Negative
    A phishing email that the model fails to detect.

Examining these cases helps diagnose weaknesses in the classifier.
"""

cases = {
    "true_positive": (df["label"] == 1) & (df["pred"] == 1),
    "true_negative": (df["label"] == 0) & (df["pred"] == 0),
    "false_positive": (df["label"] == 0) & (df["pred"] == 1),
    "false_negative": (df["label"] == 1) & (df["pred"] == 0),
}


"""
Initialise the LIME explainer.

The class names correspond to the labels used by the model.
This allows LIME to present explanations in a more interpretable way.
"""

explainer = LimeTextExplainer(class_names=["Legitimate", "Phishing"])


print("Generating LIME explanations...")

for case_name, mask in cases.items():

    subset = df[mask]

    # If the dataset does not contain an example of this case,
    # skip it rather than crashing the script.
    if subset.empty:
        print(f"Skipping {case_name}: no example found.")
        continue

    # Select the first available example
    row = subset.iloc[0]

    email_text = row["Email Text"]

    """
    LIME works by slightly perturbing the text and observing how
    the model's prediction changes. From this it estimates which
    words contributed most strongly to the final decision.
    """

    explanation = explainer.explain_instance(
        email_text,
        predict_proba_for_lime,
        num_features=10
    )

    output_file = f"results/lime_samples/{case_name}.html"

    explanation.save_to_file(output_file)

    print(f"Saved explanation for {case_name}: {output_file}")


print("\nExplainability stage completed successfully.")
print("HTML explanation files are stored in results/lime_samples/")