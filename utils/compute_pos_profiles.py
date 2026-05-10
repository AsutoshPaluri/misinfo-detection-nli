"""Compute per-class POS distribution profiles from the LIAR-3class training split.

Output: models/pos_class_profiles.json with structure
    {
      "pos_keys":    [NOUN, VERB, ADJ, ...],
      "class_names": [Disinformation, Misinformation, Real],
      "class_means": {Disinformation: {NOUN: 0.18, ...}, ...},
      "class_stds":  {Disinformation: {NOUN: 0.06, ...}, ...},
      "global_mean": {NOUN: 0.18, ...},
      "n_per_class": {Disinformation: 2511, ...},
    }

Used by Streamlit Tab 3 (POS Breakdown). One-time computation — re-run only if
the LIAR splits or POS bucketing change.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import nltk
import numpy as np
from nltk.tokenize import word_tokenize
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.linguistic_features import POS_KEYS, _pos_bucket
from utils.multiclass_classifier import CLASS_NAMES, load_liar_3class

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "models", "pos_class_profiles.json")


def pos_distribution(text: str) -> dict[str, float]:
    """POS distribution (fractions summing to 1) over the 9 buckets in POS_KEYS."""
    tokens = word_tokenize(text or "")
    if not tokens:
        return {k: 0.0 for k in POS_KEYS}
    tagged = nltk.pos_tag(tokens)
    counts = {k: 0 for k in POS_KEYS}
    for _, tag in tagged:
        counts[_pos_bucket(tag)] += 1
    total = sum(counts.values()) or 1
    return {k: counts[k] / total for k in POS_KEYS}


def main() -> None:
    # Make sure NLTK has the bits it needs (averaged_perceptron_tagger + punkt).
    for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger",
                "averaged_perceptron_tagger_eng"):
        try:
            nltk.data.find(pkg)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

    train, _, _ = load_liar_3class()
    print(f"Computing POS profiles over {len(train)} LIAR-3class training rows…")

    per_class: dict[str, list[dict[str, float]]] = {c: [] for c in CLASS_NAMES}
    for stmt, y in tqdm(zip(train["statement"], train["y"]),
                        total=len(train), unit="row"):
        per_class[CLASS_NAMES[int(y)]].append(pos_distribution(stmt))

    class_means: dict[str, dict[str, float]] = {}
    class_stds:  dict[str, dict[str, float]] = {}
    n_per_class: dict[str, int] = {}

    for cls in CLASS_NAMES:
        rows = per_class[cls]
        n_per_class[cls] = len(rows)
        if not rows:
            class_means[cls] = {k: 0.0 for k in POS_KEYS}
            class_stds[cls]  = {k: 0.0 for k in POS_KEYS}
            continue
        arr = np.array([[r[k] for k in POS_KEYS] for r in rows], dtype=float)
        class_means[cls] = {k: float(arr[:, i].mean()) for i, k in enumerate(POS_KEYS)}
        class_stds[cls]  = {k: float(arr[:, i].std() + 1e-9) for i, k in enumerate(POS_KEYS)}

    all_rows = [r for rows in per_class.values() for r in rows]
    arr = np.array([[r[k] for k in POS_KEYS] for r in all_rows], dtype=float)
    global_mean = {k: float(arr[:, i].mean()) for i, k in enumerate(POS_KEYS)}

    out = {
        "pos_keys":    POS_KEYS,
        "class_names": CLASS_NAMES,
        "class_means": class_means,
        "class_stds":  class_stds,
        "global_mean": global_mean,
        "n_per_class": n_per_class,
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {OUT}")
    print("Class means:")
    for cls in CLASS_NAMES:
        compact = {k: f"{v:.3f}" for k, v in class_means[cls].items()}
        print(f"  {cls:18s} n={n_per_class[cls]:>5}  {compact}")


if __name__ == "__main__":
    main()
