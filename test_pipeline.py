"""Quick end-to-end smoke test of the full classification pipeline."""
import os
import sys

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append(os.path.dirname(__file__))
from utils.linguistic_features import extract_features

ROOT = os.path.dirname(__file__)
MODELS_DIR = os.path.join(ROOT, "models")

bundle = joblib.load(os.path.join(MODELS_DIR, "stage4_ensemble.joblib"))
llm_dir = os.path.join(MODELS_DIR, "stage3_distilbert")
tok = AutoTokenizer.from_pretrained(llm_dir)
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
mdl = AutoModelForSequenceClassification.from_pretrained(llm_dir).to(device).eval()


def classify(text):
    tf_pr = bundle["tfidf"].predict_proba([text])[0]
    ling_pr = bundle["linguistic"].predict_proba([text])[0]
    enc = tok([text], truncation=True, padding="max_length",
              max_length=96, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = mdl(**enc).logits
    llm_pr = F.softmax(logits, dim=-1).cpu().numpy()[0]
    meta_in = np.hstack([tf_pr, ling_pr, llm_pr]).reshape(1, -1)
    final = bundle["meta"].predict_proba(meta_in)[0]
    return {
        "pred": "REAL" if int(np.argmax(final)) == 1 else "FAKE",
        "confidence": round(float(final.max()), 3),
        "tfidf": {"fake": round(float(tf_pr[0]), 3), "real": round(float(tf_pr[1]), 3)},
        "ling":  {"fake": round(float(ling_pr[0]), 3), "real": round(float(ling_pr[1]), 3)},
        "llm":   {"fake": round(float(llm_pr[0]), 3), "real": round(float(llm_pr[1]), 3)},
    }


samples = [
    "The Earth orbits the Sun once every 365.25 days.",
    "BREAKING: 5G towers are secretly mind-controlling Americans, the CIA admitted last night!!!",
    "The governor announced a new $200 million education budget last Tuesday.",
    "Vaccines contain microchips that track your every move, wake up sheeple!",
]
for s in samples:
    r = classify(s)
    print(f"\n[{r['pred']} conf={r['confidence']}] {s[:80]}")
    print(f"    tfidf={r['tfidf']}  ling={r['ling']}  llm={r['llm']}")
