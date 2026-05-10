"""Stage 2: linguistic-features-only classifier."""
import json
import os
import sys
import time
import warnings

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.append(os.path.dirname(__file__))
from utils.data_loader import load, DEFAULT
from utils.linguistic_features import LinguisticFeatureExtractor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(__file__)
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
DATASET = DEFAULT
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_models():
    return {
        "LogReg_Ling": Pipeline([
            ("feat", LinguisticFeatureExtractor()),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0)),
        ]),
        "LinearSVM_Ling": Pipeline([
            ("feat", LinguisticFeatureExtractor()),
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(C=1.0)),
        ]),
        "RandomForest_Ling": Pipeline([
            ("feat", LinguisticFeatureExtractor()),
            ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)),
        ]),
        "GBDT_Ling": Pipeline([
            ("feat", LinguisticFeatureExtractor()),
            ("clf", GradientBoostingClassifier(random_state=42)),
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
            "stage": 2, "model": name, "dataset": DATASET,
            "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
            "f1_real": round(f1_pos, 4), "seconds": round(dur, 2),
        })
        if f1 > best_f1:
            best_f1, best_name, best_pipe = f1, name, pipe

    print(f"\nBest: {best_name}  macroF1={best_f1:.4f}")
    joblib.dump(best_pipe, os.path.join(MODELS_DIR, "stage2_best.joblib"))
    with open(os.path.join(RESULTS_DIR, "stage2_results.json"), "w") as f:
        json.dump({"best": best_name, "dataset": DATASET, "results": results}, f, indent=2)
    print(classification_report(y_test, best_pipe.predict(X_test)))


if __name__ == "__main__":
    main()
