# 🛡️ PhishGuard-AI

## Overview
PhishGuard-AI is a machine learning-based prototype designed to detect phishing emails using natural language processing techniques.  

The system analyses the text of an email and predicts whether it is **Phishing** or **Legitimate**, and provides an explanation using Explainable AI (LIME) to show which words influenced the decision.

---

## Features
- Random Forest phishing detection model  
- TF-IDF text feature extraction  
- Cross-dataset evaluation (Kaggle → Zenodo)  
- LIME explainability for model interpretation  
- Interactive Streamlit web application  
- Visual probability and explanation outputs  

---

## Project Structure

PhishGuard-AI/
│
├── app/                 # Streamlit application  
├── data/                # Datasets (Kaggle + Zenodo)  
├── models/              # Trained model and vectorizer  
├── results/             # Evaluation reports and LIME outputs  
├── src/                 # Training, validation, and processing scripts  
├── .streamlit/          # UI configuration  
├── requirements.txt     # Project dependencies  
└── README.md            # Project documentation  

---

## Installation and Setup

### 1. Create a virtual environment
python -m venv venv

### 2. Activate the environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

### 3. Install dependencies
pip install -r requirements.txt

---

## Running the Application

streamlit run app/app.py

Then open: http://localhost:8501

---

## How to Use

1. Paste the content of an email into the input box  
2. Click **Analyze Email**  
3. View:
   - Prediction (Phishing or Legitimate)
   - Confidence score
   - Probability distribution
   - LIME explanation  

---

## Model Information

- Classifier: Random Forest  
- Feature Extraction: TF-IDF  
- Explainability: LIME  

---

## Evaluation

The model was trained on a Kaggle phishing dataset and evaluated on an independent Zenodo dataset to assess generalisation.

---

## Notes

This project is an educational prototype and should not be used as the sole basis for real-world security decisions.

---

## Author

Nayyaf Alotaibi  
BSc Computing  
City, University of London
