"""
app.py

Purpose
-------
This script implements the Streamlit prototype interface for the
PhishGuard-AI phishing detection system.

Users can paste the contents of an email and receive:
- a phishing/legitimate classification
- a confidence score
- an explanation showing which words influenced the prediction.

The interface demonstrates how the trained machine learning model
can be used in a simple interactive environment.
"""

import os
import re
import joblib
import streamlit as st

from lime.lime_text import LimeTextExplainer

import streamlit as st

st.set_page_config(
    page_title="PhishGuard-AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def clean_text(text):
    """
    Apply the same preprocessing used during training and validation.

    Keeping preprocessing consistent is very important in machine learning.
    The model was trained on cleaned text, so any user input must go through
    the same pipeline before prediction.
    """

    text = str(text).lower()
    text = re.sub(r"[^\w\s]", "", text)

    return text


@st.cache_resource
def load_artifacts():
    """
    Load the trained model and TF-IDF vectorizer from disk.

    Streamlit reruns the script when the user interacts with the interface.
    Caching avoids loading the same files repeatedly and makes the app faster.
    """

    model = joblib.load("models/model.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")

    return model, vectorizer


def predict_email(email_text, model, vectorizer):
    """
    Generate a prediction and confidence score for a single email.

    Returns:
    - prediction label as an integer
    - confidence score as a float
    - full probability array for both classes

    This is useful for debugging the app and understanding whether
    the model is strongly biased toward one class.
    """

    cleaned = clean_text(email_text)
    transformed = vectorizer.transform([cleaned])

    prediction = model.predict(transformed)[0]
    probabilities = model.predict_proba(transformed)[0]
    confidence = max(probabilities)

    return prediction, confidence, probabilities

def predict_proba_for_lime(texts, model, vectorizer):
    """
    LIME requires a prediction-probability function that accepts raw text input.

    This helper function:
    1. Cleans the raw text
    2. Converts it using the saved TF-IDF vectorizer
    3. Returns class probabilities from the trained model
    """

    cleaned = [clean_text(text) for text in texts]
    transformed = vectorizer.transform(cleaned)

    return model.predict_proba(transformed)


# ---------------------------------------------------------
# Streamlit page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="PhishGuard-AI",
    page_icon="📧",
    layout="wide"
)

# Load model artifacts once at startup
model, vectorizer = load_artifacts()


# ---------------------------------------------------------
# Header section
# ---------------------------------------------------------

st.title("🛡️ PhishGuard-AI")
st.success("Paste an email below and click **Analyze Email** to see the prediction.")
st.markdown(
"""
### AI-Based Phishing Email Detection and Explanation Platform

This prototype analyses email text and predicts whether the message is **Phishing** or **Legitimate**.

The system uses a machine learning classifier and provides **Explainable AI insights**
showing which words influenced the model's decision.
"""
)


st.write(
    "This prototype analyses the content of an email and predicts whether it is "
    "**Phishing** or **Legitimate**. It also provides a LIME explanation showing "
    "which words most influenced the decision."
)

st.info(
    "This is an educational prototype and should not be used as the sole basis "
    "for real-world security decisions.")

# ---------------------------------------------------------
# Sidebar – project information
# ---------------------------------------------------------

st.sidebar.title("PhishGuard-AI")

st.sidebar.write(
"""
PhishGuard-AI is a machine learning prototype designed to detect
phishing emails using natural language processing techniques.

The system analyses the text of an email and predicts whether
it is likely to be phishing or legitimate.
"""
)

st.sidebar.subheader("How to use")

st.sidebar.write(
"""
1. Paste an email into the text box.
2. Click **Analyze Email**.
3. Review the prediction and explanation.
"""
)

st.sidebar.subheader("Model")

st.sidebar.write(
"""
Classifier: Random Forest  
Features: TF-IDF  
Explainability: LIME
"""
)

# ---------------------------------------------------------
# Example input section
# ---------------------------------------------------------

st.markdown("### 🧪 Example Emails")

col1, col2 = st.columns(2)

with col1:
    if st.button("Load phishing example"):
        st.session_state["email_text"] = (
            "Dear customer, your account has been suspended due to unusual activity. "
            "Please verify your login details immediately by clicking the secure link below."
        )

with col2:
    if st.button("Load legitimate example"):
        st.session_state["email_text"] = (
            "Hi team, just a reminder that tomorrow's project meeting will take place at 10am. "
            "Please review the agenda attached before the session.")

# ---------------------------------------------------------
# Main input section
# ---------------------------------------------------------

"""
The main input area is placed inside a form so that the user
can clearly see where to paste the email and where to run the
analysis. This creates a more structured workflow and makes
the interface feel more polished.
"""

default_text = st.session_state.get("email_text", "")

st.divider()

with st.container(border=True):

    st.markdown("## 📧 Email Analysis")

    st.write(
        "Paste the contents of an email below, then click **Analyze Email** "
        "to generate a phishing prediction and explanation."
    )

    with st.form("analysis_form"):

        email_input = st.text_area(
            "Paste email text here:",
            value=default_text,
            height=250,
            placeholder="Paste the contents of an email here..."
        )

        analyze_clicked = st.form_submit_button(
            "🔎 Analyze Email",
            use_container_width=True,
            type="primary"
        )


# ---------------------------------------------------------
# Run prediction
# ---------------------------------------------------------

if analyze_clicked:

    if not email_input.strip():
        st.warning("Please paste some email text before running the analysis.")

    else:
        prediction, confidence, probabilities = predict_email(email_input, model, vectorizer)

        label = "Phishing" if prediction == 1 else "Legitimate"

        # ---------------------------------------------------------
        # Display prediction result
        # ---------------------------------------------------------

        st.markdown("### 🔍 Prediction Result")

        """
        The output section is organised into two columns so that
        the classification result and the probability distribution
        are clearly separated. This makes the interface easier to
        read and improves the overall usability of the prototype.
        """

        col_result, col_probs = st.columns(2)

        with col_result:

            # Show the predicted class clearly to the user
            if prediction == 1:
                st.error(f"Prediction: {label}")
            else:
                st.success(f"Prediction: {label}")

            # Show the confidence level of the predicted class
            st.write(f"**Confidence:** {confidence:.2%}")

        with col_probs:

            # Display probability that the email is legitimate
            st.write(f"Legitimate probability: {probabilities[0]:.2%}")
            st.progress(probabilities[0])

            # Display probability that the email is phishing
            st.write(f"Phishing probability: {probabilities[1]:.2%}")
            st.progress(probabilities[1])


        # ---------------------------------------------------------
        # Generate and display LIME explanation
        # ---------------------------------------------------------

        st.divider()
        st.markdown("## 🧠 LIME Explanation")

        st.write(
            "The explanation below shows which words pushed the model towards a "
            "**phishing** or **legitimate** prediction."
        )

        # Create the LIME explainer
        explainer = LimeTextExplainer(class_names=["Legitimate", "Phishing"])

        # Generate an explanation for the current email input
        explanation = explainer.explain_instance(
            email_input,
            lambda texts: predict_proba_for_lime(texts, model, vectorizer),
            num_features=10
        )

        # Separate LIME features into phishing-supporting and legitimate-supporting groups
        phishing_features = []
        legitimate_features = []

        for feature, weight in explanation.as_list():
            if weight >= 0:
                phishing_features.append((feature, weight))
            else:
                legitimate_features.append((feature, abs(weight)))

        """
        The explanation is displayed in two columns so that phishing
        indicators and legitimate indicators are visually separated.
        This makes the output easier to read and improves the overall
        presentation of the prototype.
        """

        col_phish, col_legit = st.columns(2)

        with col_phish:
            st.markdown("### Words suggesting phishing")

            if phishing_features:
                for feature, weight in phishing_features:
                    st.write(f"**{feature}**  (+{weight:.4f})")
                    bar_value = min(weight / 0.2, 1.0)
                    st.progress(bar_value)
            else:
                st.write("No strong phishing indicators found in this explanation.")

        with col_legit:
            st.markdown("### Words suggesting legitimate email")

            if legitimate_features:
                for feature, weight in legitimate_features:
                    st.write(f"**{feature}**  (-{weight:.4f})")
                    bar_value = min(weight / 0.2, 1.0)
                    st.progress(bar_value)
            else:
                st.write("No strong legitimate indicators found in this explanation.")

        # Save latest explanation as an HTML file for reference
        os.makedirs("results/lime_samples", exist_ok=True)
        latest_explanation_path = "results/lime_samples/latest_app_explanation.html"
        explanation.save_to_file(latest_explanation_path)

        st.caption(f"Detailed HTML explanation saved to: {latest_explanation_path}")


        # ---------------------------------------------------------
        # Footer
        # ---------------------------------------------------------

        st.markdown("---")
        st.caption("PhishGuard-AI prototype built using Random Forest, TF-IDF, LIME, and Streamlit.")