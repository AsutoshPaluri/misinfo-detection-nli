"""Stage 1: baseline ML models on LIAR (binary real/fake).

Uses TF-IDF features + four classifiers and reports accuracy/F1 on the
LIAR test split. Saves the best model to models/stage1_best.joblib.
"""
import json
import os
import sys
import time
import warnings

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

sys.path.append(os.path.dirname(__file__))
from utils.data_loader import load, DEFAULT

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(__file__)
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
DATASET = DEFAULT
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_models():
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
    )
    return {
        "LogisticRegression": Pipeline([
            ("tfidf", tfidf), ("clf", LogisticRegression(max_iter=2000, C=2.0)),
        ]),
        "MultinomialNB": Pipeline([
            ("tfidf", tfidf), ("clf", MultinomialNB()),
        ]),
        "LinearSVM": Pipeline([
            ("tfidf", tfidf), ("clf", LinearSVC(C=1.0)),
        ]),
        "RandomForest": Pipeline([
            ("tfidf", tfidf),
            ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)),
        ]),
    }


def main():
    train, valid, test = load()
    X_train = list(train["statement"]) + list(valid["statement"])
    y_train = list(train["y"]) + list(valid["y"])
    X_test, y_test = list(test["statement"]), list(test["y"])

    print(f"dataset: {DATASET}   train: {len(X_train)}   test: {len(X_test)}")
    results = []
    best_f1, best_name, best_pipe = -1, None, None

    for name, pipe in build_models().items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        f1_pos = f1_score(y_test, preds, pos_label=1)
        dur = time.time() - t0
        print(f"{name:20s}  acc={acc:.4f}  macroF1={f1:.4f}  F1(real)={f1_pos:.4f}  ({dur:.1f}s)")
        results.append({
            "stage": 1, "model": name, "dataset": DATASET,
            "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
            "f1_real": round(f1_pos, 4), "seconds": round(dur, 2),
        })
        if f1 > best_f1:
            best_f1, best_name, best_pipe = f1, name, pipe

    print(f"\nBest: {best_name}  macroF1={best_f1:.4f}")
    joblib.dump(best_pipe, os.path.join(MODELS_DIR, "stage1_best.joblib"))
    with open(os.path.join(RESULTS_DIR, "stage1_results.json"), "w") as f:
        json.dump({"best": best_name, "dataset": DATASET, "results": results}, f, indent=2)
    print("classification report:\n", classification_report(y_test, best_pipe.predict(X_test)))


if __name__ == "__main__":
    main()
