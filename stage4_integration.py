"""Stage 4: integration — meta-learner combining Stages 1, 2, 3.

Pulls probabilistic outputs from:
  - Stage 1 TF-IDF baseline (LogisticRegression on TF-IDF)
  - Stage 2 linguistic-only (RandomForest on hand-crafted features)
  - Stage 3 fine-tuned RoBERTa-base
Then trains a meta LogisticRegression that stacks those probabilities.
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append(os.path.dirname(__file__))
from stage3_llm import TextDataset, device_of_choice, MAX_LEN
from utils.data_loader import load, DEFAULT
from utils.linguistic_features import LinguisticFeatureExtractor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(__file__)
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
DATASET = DEFAULT


def llm_probabilities(texts, model_dir):
    device = device_of_choice()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    ds = TextDataset(texts, [0] * len(texts), tokenizer)
    loader = DataLoader(ds, batch_size=32)
    probs = []
    for batch in tqdm(loader, desc="llm predict", leave=False):
        inputs = {
            "input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device),
        }
        with torch.no_grad():
            logits = model(**inputs).logits
        probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def build_tfidf_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                  min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, C=2.0)),
    ])


def build_linguistic_model():
    from sklearn.ensemble import RandomForestClassifier
    return Pipeline([
        ("feat", LinguisticFeatureExtractor()),
        ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)),
    ])


def main():
    train, valid, test = load()
    print(f"dataset: {DATASET}   train {len(train)}   valid {len(valid)}   test {len(test)}")

    X_stack_train = list(valid["statement"])
    y_stack_train = list(valid["y"])
    X_test = list(test["statement"])
    y_test = list(test["y"])

    tfidf_model = build_tfidf_model()
    tfidf_model.fit(train["statement"], train["y"])

    ling_model = build_linguistic_model()
    ling_model.fit(train["statement"], train["y"])

    llm_dir = os.path.join(MODELS_DIR, "stage3_llm")

    tf_val = tfidf_model.predict_proba(X_stack_train)
    ling_val = ling_model.predict_proba(X_stack_train)
    llm_val = llm_probabilities(X_stack_train, llm_dir)

    tf_te = tfidf_model.predict_proba(X_test)
    ling_te = ling_model.predict_proba(X_test)
    llm_te = llm_probabilities(X_test, llm_dir)

    def stack(tf, ling, llm):
        return np.hstack([tf, ling, llm])

    meta_X_train = stack(tf_val, ling_val, llm_val)
    meta_X_test = stack(tf_te, ling_te, llm_te)

    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(meta_X_train, y_stack_train)
    preds = meta.predict(meta_X_test)

    acc = accuracy_score(y_test, preds)
    f1_macro = f1_score(y_test, preds, average="macro")
    f1_pos = f1_score(y_test, preds, pos_label=1)
    print(f"Ensemble  acc={acc:.4f}  macroF1={f1_macro:.4f}  F1(real)={f1_pos:.4f}")
    print(classification_report(y_test, preds))

    component_scores = {}
    for name, tepr in [("tfidf_only", tf_te), ("ling_only", ling_te), ("llm_only", llm_te)]:
        p = tepr.argmax(axis=1)
        component_scores[name] = {
            "accuracy": round(accuracy_score(y_test, p), 4),
            "macro_f1": round(f1_score(y_test, p, average="macro"), 4),
            "f1_real": round(f1_score(y_test, p, pos_label=1), 4),
        }
    print("component (arg-max) scores:", json.dumps(component_scores, indent=2))

    joblib.dump({
        "tfidf": tfidf_model,
        "linguistic": ling_model,
        "meta": meta,
    }, os.path.join(MODELS_DIR, "stage4_ensemble.joblib"))

    with open(os.path.join(RESULTS_DIR, "stage4_results.json"), "w") as f:
        json.dump({
            "dataset": DATASET,
            "ensemble": {
                "accuracy": round(float(acc), 4),
                "macro_f1": round(float(f1_macro), 4),
                "f1_real": round(float(f1_pos), 4),
            },
            "components_argmax": component_scores,
        }, f, indent=2)


if __name__ == "__main__":
    main()
