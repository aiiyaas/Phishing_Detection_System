
# ============================================================
# PHISHING DETECTION SYSTEM - LIVE DEMO
# Character-level Logistic Regression
# ============================================================

import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("=" * 55)
print("       PHISHING DETECTION SYSTEM")
print("=" * 55)

DATA_PATH = Path(__file__).parent / "data" / "processed" / "prepared_dataset.parquet"

df = pd.read_parquet(DATA_PATH)

print("\nDataset loaded successfully!")
print("Training data:", len(df), "emails")


# ============================================================
# 2. PREPARE DATA
# ============================================================

X = df["body"].astype(str)

# Remove preprocessing marker
X = X.str.replace(
    "<|EMAIL_SEPARATOR|>",
    " ",
    regex=False
).str.strip()

y = df["label"].astype(int)


# ============================================================
# 3. TRAIN CHARACTER-LEVEL MODEL
# ============================================================

print("\nTraining AI model...")

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        lowercase=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

model.fit(X, y)

print("Model trained successfully!")


# ============================================================
# 4. EMAIL ANALYSIS FUNCTION
# ============================================================

def analyze_email(email_text):

    email_text = email_text.replace(
        "<|EMAIL_SEPARATOR|>",
        " "
    ).strip()

    prediction = model.predict([email_text])[0]

    probabilities = model.predict_proba([email_text])[0]

    classes = model.classes_

    phishing_probability = probabilities[
        list(classes).index(1)
    ]

    legitimate_probability = probabilities[
        list(classes).index(0)
    ]

    print("\n" + "=" * 55)
    print("                 ANALYSIS RESULT")
    print("=" * 55)

    if prediction == 1:

        print("\n⚠️  PHISHING DETECTED")
        print("This email may be malicious.")

    else:

        print("\n✅ LEGITIMATE EMAIL")
        print("The email was classified as legitimate.")

    print("\nPrediction probabilities:")
    print(
        f"Legitimate: {legitimate_probability * 100:.2f}%"
    )
    print(
        f"Phishing:   {phishing_probability * 100:.2f}%"
    )

    print("=" * 55)


# ============================================================
# 5. INTERACTIVE DEMO
# ============================================================

while True:

    print("\nPaste an email message below.")
    print("Type EXIT to close the program.\n")

    email_text = input("Email: ")

    if email_text.strip().upper() == "EXIT":
        print("\nDemo stopped.")
        break

    if not email_text.strip():
        print("\nEmpty message. Please enter an email.")
        continue

    analyze_email(email_text)
