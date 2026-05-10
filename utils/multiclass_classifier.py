"""3-class LIAR classifier: Real / Misinformation / Disinformation.

Label mapping
  - DISINFORMATION (0): pants-fire, false          — deliberate fabrication
  - MISINFORMATION  (1): barely-true, half-true    — partial / misleading
  - REAL            (2): mostly-true, true          — credible

Trains a TF-IDF + LogReg pipeline on LIAR train+valid splits.
Saved to models/stage3b_multiclass.joblib.
"""
import json
import os
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")

LIAR_COLS = [
    "id", "label", "statement", "subjects", "speaker", "job",
    "state", "party", "barely_true_counts", "false_counts",
    "half_true_counts", "mostly_true_counts", "pants_on_fire_counts",
    "context",
]

CLASS_MAP = {
    "pants-fire": 0,
    "false":      0,   # disinformation
    "barely-true": 1,
    "half-true":   1,  # misinformation
    "mostly-true": 2,
    "true":        2,  # real
}

CLASS_NAMES  = ["Disinformation", "Misinformation", "Real"]
CLASS_COLORS = ["#e74c3c",        "#e67e22",        "#27ae60"]
CLASS_ICONS  = ["🚨",             "⚠️",              "✅"]
CLASS_DESC   = [
    "This content shows signs of intentional deception — fabricated facts, "
    "propaganda-style language, or claims that are demonstrably false.",
    "This content contains misleading or partially false information. "
    "It may not be intentionally deceptive but can spread inaccuracies.",
    "This content appears credible. The claims align with verifiable "
    "information and show no strong signs of manipulation.",
]


def _read_split(path):
    df = pd.read_csv(path, sep="\t", header=None, names=LIAR_COLS, quoting=3)
    df = df.dropna(subset=["statement", "label"])
    df["statement"] = df["statement"].astype(str)
    df["y"] = df["label"].map(CLASS_MAP)
    df = df.dropna(subset=["y"]).copy()
    df["y"] = df["y"].astype(int)
    return df


def load_liar_3class():
    base = os.path.join(ROOT, "data", "liar")
    train = _read_split(os.path.join(base, "train.tsv"))
    valid = _read_split(os.path.join(base, "valid.tsv"))
    test  = _read_split(os.path.join(base, "test.tsv"))
    return train, valid, test


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=50000,
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=3000,
            C=1.5,
            multi_class="multinomial",
            solver="lbfgs",
            class_weight="balanced",
        )),
    ])


def train_and_save():
    train, valid, test = load_liar_3class()
    X_tr = list(train["statement"]) + list(valid["statement"])
    y_tr = list(train["y"])        + list(valid["y"])

    pipe = build_pipeline()
    pipe.fit(X_tr, y_tr)

    preds = pipe.predict(test["statement"])
    acc   = accuracy_score(test["y"], preds)
    f1    = f1_score(test["y"], preds, average="macro")
    print(f"3-class LIAR  acc={acc:.4f}  macroF1={f1:.4f}")
    print(classification_report(test["y"], preds, target_names=CLASS_NAMES))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(pipe, os.path.join(MODELS_DIR, "stage3b_multiclass.joblib"))

    with open(os.path.join(RESULTS_DIR, "stage3b_results.json"), "w") as f:
        json.dump({
            "model": "TF-IDF + LogReg (3-class LIAR)",
            "classes": CLASS_NAMES,
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
        }, f, indent=2)
    return pipe


def load_model():
    path = os.path.join(MODELS_DIR, "stage3b_multiclass.joblib")
    if not os.path.exists(path):
        return train_and_save()
    return joblib.load(path)


if __name__ == "__main__":
    train_and_save()
