
# ============================================================
# PHISHING DETECTION SYSTEM
# Complete Project Pipeline
# ============================================================

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n========== 1. DATASET LOADING ==========")

DATA_PATH = "data/raw/meajor_cleaned_preprocessed.parquet.gzip"

df = pd.read_parquet(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n========== 2. EXPLORATORY DATA ANALYSIS ==========")

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df["label"].value_counts(dropna=False))

print("\nClass distribution (%):")
print(
    (df["label"].value_counts(normalize=True) * 100).round(2)
)

print("\nDuplicate rows:", df.duplicated().sum())

print("\nMissing email bodies:", df["body"].isnull().sum())

print("\nURL analysis:")

if "url_count" in df.columns:
    print("Emails without URLs:", (df["url_count"] == 0).sum())
    print("Emails with URLs:", (df["url_count"] > 0).sum())

    print("\nAverage URL count by label:")
    print(df.groupby("label")["url_count"].mean())

print("\nAttachment analysis:")

if "has_attachments" in df.columns:
    print(df["has_attachments"].value_counts(dropna=False))

    print("\nAttachments by label:")
    print(df.groupby("label")["attachment_count"].mean())


# ============================================================
# 3. DATA CLEANING
# ============================================================

print("\n========== 3. DATA CLEANING ==========")

# Remove records without label or body
df = df.dropna(subset=["label", "body"]).copy()

# Clean email body
df["body"] = df["body"].astype(str).str.strip()

# Remove empty bodies
df = df[df["body"] != ""]

# Remove conflicting bodies
label_counts = df.groupby("body")["label"].nunique()

conflicting_bodies = label_counts[
    label_counts > 1
].index

print("Conflicting bodies:", len(conflicting_bodies))

df = df[~df["body"].isin(conflicting_bodies)].copy()

# Remove duplicate email bodies
df = df.drop_duplicates(subset=["body"]).copy()

# Convert labels to integers
df["label"] = df["label"].astype(int)

print("\nPrepared dataset shape:", df.shape)

print("\nPrepared class distribution:")
print(df["label"].value_counts())

print("\nMissing bodies:", df["body"].isnull().sum())
print("Duplicate bodies:", df["body"].duplicated().sum())

# Save prepared dataset
os.makedirs("data/processed", exist_ok=True)

df.to_parquet(
    "data/processed/prepared_dataset.parquet",
    index=False
)

print("\nPrepared dataset saved successfully!")


# ============================================================
# 4. TRAIN-TEST SPLIT
# ============================================================

print("\n========== 4. TRAIN-TEST SPLIT ==========")

X = df["body"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# Remove EMAIL_SEPARATOR for the main word-level experiment
X_train_clean = X_train.str.replace(
    "<|EMAIL_SEPARATOR|>",
    " ",
    regex=False
)

X_test_clean = X_test.str.replace(
    "<|EMAIL_SEPARATOR|>",
    " ",
    regex=False
)


# ============================================================
# 5. WORD-LEVEL LOGISTIC REGRESSION
# ============================================================

print("\n========== 5. LOGISTIC REGRESSION ==========")

lr_model_clean = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

lr_model_clean.fit(X_train_clean, y_train)

lr_predictions = lr_model_clean.predict(X_test_clean)

lr_accuracy = accuracy_score(y_test, lr_predictions)
lr_precision = precision_score(y_test, lr_predictions)
lr_recall = recall_score(y_test, lr_predictions)
lr_f1 = f1_score(y_test, lr_predictions)

print("\nWord-level Logistic Regression Results:")
print("Accuracy:", round(lr_accuracy, 4))
print("Precision:", round(lr_precision, 4))
print("Recall:", round(lr_recall, 4))
print("F1-score:", round(lr_f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    lr_predictions,
    target_names=["Legitimate", "Phishing"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_predictions))


# ============================================================
# 6. NAIVE BAYES
# ============================================================

print("\n========== 6. NAIVE BAYES ==========")

nb_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", MultinomialNB())
])

nb_model.fit(X_train_clean, y_train)

nb_predictions = nb_model.predict(X_test_clean)

nb_accuracy = accuracy_score(y_test, nb_predictions)
nb_precision = precision_score(y_test, nb_predictions)
nb_recall = recall_score(y_test, nb_predictions)
nb_f1 = f1_score(y_test, nb_predictions)

print("\nNaive Bayes Results:")
print("Accuracy:", round(nb_accuracy, 4))
print("Precision:", round(nb_precision, 4))
print("Recall:", round(nb_recall, 4))
print("F1-score:", round(nb_f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    nb_predictions,
    target_names=["Legitimate", "Phishing"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, nb_predictions))


# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================

print("\n========== 7. FEATURE IMPORTANCE ==========")

vectorizer = lr_model_clean.named_steps["tfidf"]
classifier = lr_model_clean.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

top_phishing = feature_importance.sort_values(
    by="Coefficient",
    ascending=False
).head(20)

top_legitimate = feature_importance.sort_values(
    by="Coefficient",
    ascending=True
).head(20)

print("\nTop phishing-related features:")
print(top_phishing.to_string(index=False))

print("\nTop legitimate-related features:")
print(top_legitimate.to_string(index=False))


# ============================================================
# 8. EMAIL_SEPARATOR ANALYSIS
# ============================================================

print("\n========== 8. EMAIL_SEPARATOR ANALYSIS ==========")

separator_mask = df["body"].str.contains(
    "<|EMAIL_SEPARATOR|>",
    regex=False,
    na=False
)

separator_df = df[separator_mask]

print("Emails containing EMAIL_SEPARATOR:", len(separator_df))

print("\nDistribution by label:")
print(separator_df["label"].value_counts())

print("\nPercentage by class:")

for label, label_name in [(0, "Legitimate"), (1, "Phishing")]:

    total = (df["label"] == label).sum()
    count = (separator_df["label"] == label).sum()

    percentage = count / total * 100

    print(
        f"{label_name}: {count} / {total} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# 9. EMAIL_SEPARATOR ABLATION TEST
# ============================================================

print("\n========== 9. EMAIL_SEPARATOR ABLATION TEST ==========")

# Train model with original text
lr_model_original = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

lr_model_original.fit(X_train, y_train)

original_predictions = lr_model_original.predict(X_test)

print("\nWith EMAIL_SEPARATOR:")
print("Accuracy:", round(
    accuracy_score(y_test, original_predictions), 4
))
print("Precision:", round(
    precision_score(y_test, original_predictions), 4
))
print("Recall:", round(
    recall_score(y_test, original_predictions), 4
))
print("F1-score:", round(
    f1_score(y_test, original_predictions), 4
))

print("\nWithout EMAIL_SEPARATOR:")
print("Accuracy:", round(lr_accuracy, 4))
print("Precision:", round(lr_precision, 4))
print("Recall:", round(lr_recall, 4))
print("F1-score:", round(lr_f1, 4))


# ============================================================
# 10. ADVERSARIAL TESTING
# ============================================================

print("\n========== 10. ADVERSARIAL TESTING ==========")


def character_substitution(text):
    text = text.replace("o", "0")
    text = text.replace("i", "1")
    text = text.replace("a", "@")
    return text


def punctuation_insertion(text):
    return re.sub(
        r"(?<=[a-zA-Z])(?=[a-zA-Z])",
        ".",
        text
    )


def whitespace_insertion(text):
    return re.sub(
        r"(?<=[a-zA-Z])(?=[a-zA-Z])",
        " ",
        text
    )


phishing_test = X_test_clean[y_test == 1]

adversarial_tests = {
    "Original": phishing_test,
    "Character Substitution":
        phishing_test.apply(character_substitution),
    "Punctuation Insertion":
        phishing_test.apply(punctuation_insertion),
    "Whitespace Insertion":
        phishing_test.apply(whitespace_insertion)
}

adversarial_results = []

for test_name, test_data in adversarial_tests.items():

    predictions = lr_model_clean.predict(test_data)

    detected = (predictions == 1).sum()
    missed = (predictions == 0).sum()

    detection_rate = detected / len(test_data)

    adversarial_results.append({
        "Test": test_name,
        "Detected": detected,
        "Missed": missed,
        "Detection Rate": detection_rate
    })

adversarial_results_df = pd.DataFrame(adversarial_results)

print("\nWord-level Adversarial Results:")
print(adversarial_results_df.to_string(index=False))


# ============================================================
# 11. CHARACTER-LEVEL LOGISTIC REGRESSION
# ============================================================

print("\n========== 11. CHARACTER-LEVEL MODEL ==========")

char_model = Pipeline([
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

char_model.fit(X_train_clean, y_train)

char_predictions = char_model.predict(X_test_clean)

char_accuracy = accuracy_score(y_test, char_predictions)
char_precision = precision_score(y_test, char_predictions)
char_recall = recall_score(y_test, char_predictions)
char_f1 = f1_score(y_test, char_predictions)

print("\nCharacter-level Results:")
print("Accuracy:", round(char_accuracy, 4))
print("Precision:", round(char_precision, 4))
print("Recall:", round(char_recall, 4))
print("F1-score:", round(char_f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, char_predictions))


# Character-level adversarial testing

char_adversarial_results = []

for test_name, test_data in adversarial_tests.items():

    predictions = char_model.predict(test_data)

    detected = (predictions == 1).sum()
    missed = (predictions == 0).sum()

    detection_rate = detected / len(test_data)

    char_adversarial_results.append({
        "Test": test_name,
        "Detected": detected,
        "Missed": missed,
        "Detection Rate": detection_rate
    })

char_adversarial_df = pd.DataFrame(
    char_adversarial_results
)

print("\nCharacter-level Adversarial Results:")
print(char_adversarial_df.to_string(index=False))


# Compare both models

print("\n========== WORD VS CHARACTER MODEL ==========")

comparison = pd.DataFrame([
    {
        "Model": "Word-level LR",
        "Accuracy": lr_accuracy,
        "Precision": lr_precision,
        "Recall": lr_recall,
        "F1-score": lr_f1
    },
    {
        "Model": "Character-level LR",
        "Accuracy": char_accuracy,
        "Precision": char_precision,
        "Recall": char_recall,
        "F1-score": char_f1
    }
])

print(comparison.to_string(index=False))


# ============================================================
# 12. FALSE POSITIVE TESTING
# ============================================================

print("\n========== 12. FALSE POSITIVE TESTING ==========")

legitimate_test = X_test_clean[y_test == 0]

legitimate_tests = {
    "Original": legitimate_test,
    "Character Substitution":
        legitimate_test.apply(character_substitution),
    "Punctuation Insertion":
        legitimate_test.apply(punctuation_insertion),
    "Whitespace Insertion":
        legitimate_test.apply(whitespace_insertion)
}

models = {
    "Word-level Logistic Regression": lr_model_clean,
    "Character-level Logistic Regression": char_model
}

false_positive_results = []

for model_name, model in models.items():

    for test_name, test_data in legitimate_tests.items():

        predictions = model.predict(test_data)

        false_positives = (predictions == 1).sum()
        correctly_classified = (predictions == 0).sum()

        fpr = false_positives / len(test_data)

        false_positive_results.append({
            "Model": model_name,
            "Test": test_name,
            "False Positives": false_positives,
            "Correct Legitimate": correctly_classified,
            "FPR": fpr
        })

fpr_results = pd.DataFrame(false_positive_results)

print("\nFalse Positive Results:")
print(fpr_results.to_string(index=False))


# ============================================================
# 13. SOURCE DISTRIBUTION ANALYSIS
# ============================================================

print("\n========== 13. SOURCE DISTRIBUTION ANALYSIS ==========")

source_distribution = pd.crosstab(
    df["source"],
    df["label"]
)

source_distribution.columns = [
    "Legitimate",
    "Phishing"
]

print("\nNumber of emails by source:")
print(source_distribution)

source_percentages = pd.crosstab(
    df["source"],
    df["label"],
    normalize="index"
) * 100

source_percentages.columns = [
    "Legitimate (%)",
    "Phishing (%)"
]

print("\nClass distribution by source (%):")
print(source_percentages.round(2))

print("\nSource distribution analysis completed!")


# ============================================================
# 14. LEAVE-ONE-SOURCE-OUT VALIDATION
# ============================================================

print("\n========== 14. LEAVE-ONE-SOURCE-OUT VALIDATION ==========")


def create_word_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])


def create_char_model():
    return Pipeline([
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


source_df = df.dropna(
    subset=["source", "body", "label"]
).copy()

source_df["body"] = (
    source_df["body"]
    .astype(str)
    .str.replace(
        "<|EMAIL_SEPARATOR|>",
        " ",
        regex=False
    )
    .str.strip()
)

source_df = source_df[source_df["body"] != ""]

source_results = []

sources = sorted(source_df["source"].unique())

for held_out_source in sources:

    print(f"\nTesting on source: {held_out_source}")

    train_data = source_df[
        source_df["source"] != held_out_source
    ]

    test_data = source_df[
        source_df["source"] == held_out_source
    ]

    X_train_source = train_data["body"]
    y_train_source = train_data["label"].astype(int)

    X_test_source = test_data["body"]
    y_test_source = test_data["label"].astype(int)

    models = {
        "Word-level LR": create_word_model(),
        "Character-level LR": create_char_model()
    }

    for model_name, model in models.items():

        model.fit(X_train_source, y_train_source)

        predictions = model.predict(X_test_source)

        accuracy = accuracy_score(
            y_test_source,
            predictions
        )

        precision = precision_score(
            y_test_source,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test_source,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test_source,
            predictions,
            zero_division=0
        )

        source_results.append({
            "Test Source": held_out_source,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1
        })

source_results_df = pd.DataFrame(source_results)

print("\n========== SOURCE VALIDATION RESULTS ==========")
print(source_results_df.round(4).to_string(index=False))

source_results_df.to_csv(
    "source_validation_results.csv",
    index=False
)

print("\nSource validation completed!")


# ============================================================
# 15. CONFUSION MATRICES BY SOURCE
# ONLY THE FINAL GRAPH WILL BE DISPLAYED
# ============================================================

print("\n========== 15. CONFUSION MATRICES BY SOURCE ==========")

os.makedirs("confusion_matrices", exist_ok=True)

last_cm = None
last_title = None

for held_out_source in sources:

    print(f"\nTesting source: {held_out_source}")

    train_data = source_df[
        source_df["source"] != held_out_source
    ]

    test_data = source_df[
        source_df["source"] == held_out_source
    ]

    X_train_source = train_data["body"]
    y_train_source = train_data["label"].astype(int)

    X_test_source = test_data["body"]
    y_test_source = test_data["label"].astype(int)

    models = {
        "Word-level LR": create_word_model(),
        "Character-level LR": create_char_model()
    }

    for model_name, model in models.items():

        model.fit(X_train_source, y_train_source)

        predictions = model.predict(X_test_source)

        cm = confusion_matrix(
            y_test_source,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        print(f"\n{model_name}")
        print("True Negatives:", tn)
        print("False Positives:", fp)
        print("False Negatives:", fn)
        print("True Positives:", tp)

        # Save graph without displaying it
        fig, ax = plt.subplots(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Legitimate", "Phishing"],
            yticklabels=["Legitimate", "Phishing"],
            ax=ax
        )

        ax.set_title(
            f"{model_name} - {held_out_source}"
        )

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        fig.tight_layout()

        filename = (
            f"confusion_matrices/"
            f"{held_out_source}_"
            f"{model_name.replace(' ', '_')}.png"
        )

        fig.savefig(filename)

        # Store final matrix
        last_cm = cm.copy()
        last_title = f"{model_name} - {held_out_source}"

        plt.close(fig)


# ============================================================
# DISPLAY ONLY THE LAST GRAPH
# ============================================================

print("\nDisplaying final confusion matrix...")

fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    last_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Phishing"],
    yticklabels=["Legitimate", "Phishing"],
    ax=ax
)

ax.set_title(last_title)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

fig.tight_layout()

plt.show()

print("\nAll confusion matrices saved successfully!")

print("\n========== PROJECT PIPELINE COMPLETED ==========")
