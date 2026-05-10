"""Hand-crafted linguistic features: sentiment, readability, lexical, POS."""
from __future__ import annotations

import math
import re
from typing import List

import nltk
import numpy as np
import textstat
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_VADER = SentimentIntensityAnalyzer()

POS_KEYS = ["NOUN", "VERB", "ADJ", "ADV", "PRON", "DET", "NUM", "PUNCT", "OTHER"]
POS_MAP = {
    "NN": "NOUN", "NNS": "NOUN", "NNP": "NOUN", "NNPS": "NOUN",
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB",
    "VBP": "VERB", "VBZ": "VERB", "MD": "VERB",
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV",
    "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON",
    "DT": "DET", "WDT": "DET",
    "CD": "NUM",
}

FEATURE_NAMES = [
    "char_count", "word_count", "avg_word_len", "sent_count",
    "avg_sent_len", "exclaim_count", "question_count",
    "upper_ratio", "digit_ratio", "lexical_diversity",
    "flesch_reading_ease", "flesch_kincaid_grade", "gunning_fog",
    "vader_pos", "vader_neg", "vader_neu", "vader_compound",
    "pos_NOUN", "pos_VERB", "pos_ADJ", "pos_ADV",
    "pos_PRON", "pos_DET", "pos_NUM", "pos_PUNCT", "pos_OTHER",
]


def _pos_bucket(tag: str) -> str:
    if re.match(r"[^\w]", tag):
        return "PUNCT"
    return POS_MAP.get(tag, "OTHER")


_MAX_CHARS = 2000  # cap for POS tagging so long articles stay fast


def extract_features(text: str) -> List[float]:
    text = text if isinstance(text, str) else ""
    # full text drives cheap counters; truncated copy drives token-level work
    full_chars = len(text)
    text = text[:_MAX_CHARS]
    chars = len(text)
    tokens = word_tokenize(text) if text.strip() else []
    words = [t for t in tokens if any(c.isalpha() for c in t)]
    word_count = len(words)
    avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0
    sentences = nltk.sent_tokenize(text) if text.strip() else []
    sent_count = len(sentences)
    avg_sent_len = word_count / sent_count if sent_count else 0.0
    exclaim = text.count("!")
    question = text.count("?")
    letters = [c for c in text if c.isalpha()]
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters) if letters else 0.0
    digit_ratio = sum(1 for c in text if c.isdigit()) / chars if chars else 0.0
    lexical_diversity = len(set(w.lower() for w in words)) / word_count if word_count else 0.0

    try:
        flesch = textstat.flesch_reading_ease(text) if text.strip() else 0.0
        fk = textstat.flesch_kincaid_grade(text) if text.strip() else 0.0
        fog = textstat.gunning_fog(text) if text.strip() else 0.0
    except Exception:
        flesch = fk = fog = 0.0

    vader = _VADER.polarity_scores(text) if text.strip() else {"pos": 0, "neg": 0, "neu": 0, "compound": 0}

    pos_counts = {k: 0 for k in POS_KEYS}
    if tokens:
        tagged = nltk.pos_tag(tokens)
        for _, tag in tagged:
            pos_counts[_pos_bucket(tag)] += 1
        total = sum(pos_counts.values()) or 1
        pos_counts = {k: v / total for k, v in pos_counts.items()}

    return [
        full_chars, word_count, avg_word_len, sent_count, avg_sent_len,
        exclaim, question, upper_ratio, digit_ratio, lexical_diversity,
        flesch, fk, fog,
        vader["pos"], vader["neg"], vader["neu"], vader["compound"],
        *[pos_counts[k] for k in POS_KEYS],
    ]


class LinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [extract_features(t) for t in X]
        arr = np.array(rows, dtype=float)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)
