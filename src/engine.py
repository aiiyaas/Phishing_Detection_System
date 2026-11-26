from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "release.joblib"
LR = "Logistic Regression"
NB = "Naive Bayes"


def clean(text):
    return text.replace("<|EMAIL_SEPARATOR|>", " ")


def weights(pipe):
    clf = pipe["classifier"]
    if hasattr(clf, "coef_"):
        return clf.coef_[0], float(clf.intercept_[0])
    return np.diff(clf.feature_log_prob_, axis=0)[0], float(np.diff(clf.class_log_prior_)[0])


def scan(pipe, text):
    vectorizer = pipe["tfidf"]
    row = vectorizer.transform([clean(text)])
    clf = pipe["classifier"]
    probability = float(clf.predict_proba(row)[0, 1])
    label = int(clf.predict(row)[0])
    coefficients, baseline = weights(pipe)
    parts = pd.Series(row.data * coefficients[row.indices],
                      index=vectorizer.get_feature_names_out()[row.indices], dtype=float)
    risk = "High" if probability >= .8 else "Review" if probability >= .35 else "Low"
    if not row.nnz:
        risk = "Insufficient evidence"
    return dict(probability=probability, label=label, risk=risk, parts=parts,
                baseline=baseline, matched=row.nnz)
