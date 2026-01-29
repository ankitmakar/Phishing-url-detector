import streamlit as st
import joblib
import numpy as np
import re
import os

# Page config
st.set_page_config(
    page_title="AI Phishing URL Detector",
    page_icon="🔐",
    layout="centered"
)

st.title("🔐 AI-Based Phishing URL Detector")
st.write("Enter a URL to check whether it is **Safe or Phishing** using AI.")

# Load model safely
MODEL_PATH = os.path.join("model", "phishing_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found. Please train the model first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# Feature extraction
def extract_features(url):
    return [
        len(url),
        url.count('.'),
        url.count('-'),
        url.count('@'),
        url.count('?'),
        url.count('='),
        url.count('/'),
        1 if 'https' in url.lower() else 0,
        1 if re.search(r'\d', url) else 0,
        1 if 'login' in url.lower() else 0,
        1 if 'verify' in url.lower() else 0,
        1 if 'bank' in url.lower() else 0,
        1 if 'secure' in url.lower() else 0,
        1 if 'account' in url.lower() else 0
    ]

# UI input
url_input = st.text_input("🔗 Enter URL", placeholder="https://example.com")

if st.button("Analyze URL"):
    if url_input.strip() == "":
        st.warning("Please enter a URL")
    else:
        features = np.array(extract_features(url_input)).reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        if prediction == 1:
            st.error("⚠️ PHISHING URL DETECTED")
            st.write(f"Confidence: **{probability[1]*100:.2f}%**")
        else:
            st.success("✅ SAFE URL")
            st.write(f"Confidence: **{probability[0]*100:.2f}%**")

st.markdown("---")
st.caption("Built by Ankit | AI + Cybersecurity Project")
