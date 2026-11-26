"""Build both word-level pipelines using main.py's cleaned-text experiment."""
import os
import tempfile
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .engine import ROOT, BUNDLE, LR, NB, clean


def compact(x, y):
    import numpy as np
    idx = np.unique(np.linspace(0, len(x)-1, min(400, len(x)), dtype=int))
    return (x[idx], y[idx])


def build(frame):
    x, test, y, truth = train_test_split(frame.body, frame.label.astype(int),
                                          test_size=.2, random_state=42, stratify=frame.label)
    tf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
    train = tf.fit_transform(x.map(clean))
    holdout = tf.transform(test.map(clean))
    release = dict(models={}, evaluations={}, version=sklearn.__version__,
                   created=datetime.now(timezone.utc).isoformat(), train=len(y), test=len(truth))
    for name, clf in [(LR, LogisticRegression(max_iter=1000, random_state=42)), (NB, MultinomialNB())]:
        clf.fit(train, y)
        release["models"][name] = Pipeline([("tfidf", tf), ("classifier", clf)])
        pred = clf.predict(holdout)
        scores = clf.predict_proba(holdout)[:, 1]
        fpr, tpr, _ = roc_curve(truth, scores)
        precision, recall, _ = precision_recall_curve(truth, scores)
        release["evaluations"][name] = dict(cm=confusion_matrix(truth, pred, labels=[0, 1]),
                                            roc=compact(fpr, tpr), pr=compact(recall, precision))
    return release


if __name__ == "__main__":
    frame = pd.read_parquet(ROOT / "data/processed/prepared_dataset.parquet", columns=["body", "label"])
    if frame.body.isna().any() or set(frame.label.unique()) != {0, 1}:
        raise ValueError("Expected cleaned message bodies and binary labels.")
    release = build(frame)
    BUNDLE.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=BUNDLE.parent, delete=False) as tmp:
        path = tmp.name
    try:
        joblib.dump(release, path, compress=3)
        os.replace(path, BUNDLE)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    print("Saved", BUNDLE, "using scikit-learn", release["version"])
