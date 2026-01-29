import pandas as pd
import numpy as np
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("C:/Users/USER/OneDrive/Desktop/AI_Phishing_Detection/dataset/phishing_urls.csv")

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

X = data['url'].apply(extract_features).tolist()
y = data['label']

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = GaussianNB()
model.fit(X_train, y_train)

print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# Save model
joblib.dump(model, "C:/Users/USER/OneDrive/Desktop/AI_Phishing_Detection/model/phishing_model.pkl")
print("Model saved successfully")
