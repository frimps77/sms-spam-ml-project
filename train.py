"""
SMS Spam Detection — Text Classification
=========================================
Course/Group Project - Machine Learning Algorithm Applied to a Kaggle Dataset

Dataset : SMS Spam Collection Dataset
Source  : https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
          (5,572 real SMS messages labelled 'ham' (legitimate) or 'spam')

Approach     : Text analysis (NLP) — TF-IDF vectorization
Algorithm(s) : Multinomial Naive Bayes (baseline) and Logistic Regression
Task type    : Binary text classification (spam = 1 / ham = 0)

Author(s)    : <FILL IN GROUP MEMBER NAMES>
Index Number : <FILL IN INDEX NUMBERS>

This script:
  1. Loads the raw dataset from data/spam.csv
  2. Cleans and preprocesses the text (lowercasing, punctuation/number
     removal, stopword removal, TF-IDF vectorization)
  3. Splits the data into train/test sets
  4. Trains two ML models: Multinomial Naive Bayes and Logistic Regression
  5. Evaluates both models (accuracy, precision, recall, F1, confusion matrix)
  6. Saves all plots/metrics to the outputs/ folder for the report
"""

import os
import re
import json
import string
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. Paths / setup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "spam.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42

print("=" * 70)
print("SMS SPAM DETECTION - TEXT CLASSIFICATION ML PIPELINE")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print(f"\n[1] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# Encode label: ham=0, spam=1
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

# ---------------------------------------------------------------------------
# 2. Basic exploratory data analysis (EDA) -> saved as a figure for report
# ---------------------------------------------------------------------------
print("\n[2] Running exploratory data analysis ...")

df["msg_length"] = df["message"].apply(len)
df["word_count"] = df["message"].apply(lambda x: len(x.split()))

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

sns.countplot(x="label", data=df, ax=axes[0, 0], order=["ham", "spam"])
axes[0, 0].set_title(f"Class Balance (ham={ (df.label=='ham').sum() }, spam={ (df.label=='spam').sum() })")

sns.histplot(data=df, x="msg_length", hue="label", bins=40, kde=True, ax=axes[0, 1])
axes[0, 1].set_title("Message Length Distribution by Class")
axes[0, 1].set_xlim(0, 350)

sns.histplot(data=df, x="word_count", hue="label", bins=30, kde=True, ax=axes[1, 0])
axes[1, 0].set_title("Word Count Distribution by Class")
axes[1, 0].set_xlim(0, 60)

avg_len = df.groupby("label")["msg_length"].mean()
sns.barplot(x=avg_len.index, y=avg_len.values, ax=axes[1, 1])
axes[1, 1].set_title("Average Message Length by Class")
axes[1, 1].set_ylabel("Average character length")

plt.tight_layout()
eda_path = os.path.join(OUT_DIR, "eda_overview.png")
plt.savefig(eda_path, dpi=150)
plt.close()
print(f"    Saved EDA figure -> {eda_path}")
print(f"    Spam messages are on average {avg_len['spam']:.0f} chars vs {avg_len['ham']:.0f} chars for ham")

# ---------------------------------------------------------------------------
# 3. Text preprocessing
# ---------------------------------------------------------------------------
print("\n[3] Preprocessing text ...")

STOPWORDS = set("""
a an the and or but if while is are was were be been being to of in on for
with as by at from this that these those it its i you he she we they them
his her their our your my me us not no do does did doing have has had having
so than too very can will just don should now
""".split())

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)

df["clean_message"] = df["message"].apply(clean_text)
print("    Example before  :", df["message"].iloc[2][:80])
print("    Example after   :", df["clean_message"].iloc[2][:80])

# ---------------------------------------------------------------------------
# 4. Train / test split + TF-IDF vectorization
# ---------------------------------------------------------------------------
X_text = df["clean_message"]
y = df["label_num"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

print(f"\n[4] Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
print(f"    TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")

# ---------------------------------------------------------------------------
# 5. Train models
# ---------------------------------------------------------------------------
print("\n[5] Training models ...")

nb = MultinomialNB()
nb.fit(X_train, y_train)

logreg = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, class_weight="balanced")
logreg.fit(X_train, y_train)

models = {
    "Multinomial Naive Bayes": nb,
    "Logistic Regression": logreg,
}

# ---------------------------------------------------------------------------
# 6. Evaluate models
# ---------------------------------------------------------------------------
print("\n[6] Evaluating models ...\n")

results = {}
plt.figure(figsize=(7, 6))

for name, model in models.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")

    results[name] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "cv_f1_mean": round(cv_scores.mean(), 4),
        "cv_f1_std": round(cv_scores.std(), 4),
    }

    print(f"--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 score : {f1:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print(f"5-fold CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

    # Confusion matrix figure
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred: Ham", "Pred: Spam"],
                yticklabels=["Actual: Ham", "Actual: Spam"])
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, f"confusion_matrix_{name.replace(' ', '_').lower()}.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"    Saved confusion matrix -> {cm_path}\n")

    # ROC curve (combined plot)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(1)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

# Finish combined ROC plot
plt.figure(1)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
roc_path = os.path.join(OUT_DIR, "roc_curve_comparison.png")
plt.savefig(roc_path, dpi=150)
plt.close()
print(f"Saved ROC curve comparison -> {roc_path}")

# ---------------------------------------------------------------------------
# 7. Most predictive words (Logistic Regression coefficients)
# ---------------------------------------------------------------------------
feature_names = np.array(vectorizer.get_feature_names_out())
coefs = logreg.coef_[0]
top_spam_idx = np.argsort(coefs)[-15:][::-1]
top_ham_idx = np.argsort(coefs)[:15]

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
sns.barplot(x=coefs[top_spam_idx], y=feature_names[top_spam_idx], ax=axes[0], color="crimson")
axes[0].set_title("Top words indicating SPAM")
axes[0].set_xlabel("Logistic Regression coefficient")

sns.barplot(x=coefs[top_ham_idx], y=feature_names[top_ham_idx], ax=axes[1], color="seagreen")
axes[1].set_title("Top words indicating HAM (legitimate)")
axes[1].set_xlabel("Logistic Regression coefficient")

plt.tight_layout()
words_path = os.path.join(OUT_DIR, "top_predictive_words.png")
plt.savefig(words_path, dpi=150)
plt.close()
print(f"Saved top predictive words plot -> {words_path}")

# ---------------------------------------------------------------------------
# 8. Save metrics summary to JSON + text for the report
# ---------------------------------------------------------------------------
summary_path = os.path.join(OUT_DIR, "results_summary.json")
with open(summary_path, "w") as f:
    json.dump(results, f, indent=2)

txt_path = os.path.join(OUT_DIR, "results_summary.txt")
with open(txt_path, "w") as f:
    f.write("SMS SPAM DETECTION - RESULTS SUMMARY\n")
    f.write("=" * 50 + "\n\n")
    for name, metrics in results.items():
        f.write(f"{name}\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")

print(f"\n[7] Saved metrics summary -> {summary_path}, {txt_path}")
print("\nDONE. All outputs are in the 'outputs/' folder.")
