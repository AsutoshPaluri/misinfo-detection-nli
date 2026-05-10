"""Unified dataset loader. Supports LIAR (short claims) and
GonzaloA/fake_news (long articles).

Choose via env var DATASET=liar | fake_news  (default: fake_news).
Each loader returns three pandas DataFrames (train/valid/test) with
columns `statement` (text) and `y` (binary 0=fake, 1=real).
"""
from __future__ import annotations

import os

import pandas as pd

LIAR_COLS = [
    "id", "label", "statement", "subjects", "speaker", "job",
    "state", "party", "barely_true_counts", "false_counts",
    "half_true_counts", "mostly_true_counts", "pants_on_fire_counts",
    "context",
]

LIAR_BINARY_MAP = {
    "true": 1, "mostly-true": 1, "half-true": 1,
    "barely-true": 0, "false": 0, "pants-fire": 0,
}

DEFAULT = os.environ.get("DATASET", "fake_news").lower()


def _read_liar_split(path):
    df = pd.read_csv(path, sep="\t", header=None, names=LIAR_COLS, quoting=3)
    df = df.dropna(subset=["statement", "label"])
    df["statement"] = df["statement"].astype(str)
    df["y"] = df["label"].map(LIAR_BINARY_MAP)
    df = df.dropna(subset=["y"]).copy()
    df["y"] = df["y"].astype(int)
    return df[["statement", "y"]]


def load_liar():
    base = os.path.join(os.path.dirname(__file__), "..", "data", "liar")
    return (
        _read_liar_split(os.path.join(base, "train.tsv")),
        _read_liar_split(os.path.join(base, "valid.tsv")),
        _read_liar_split(os.path.join(base, "test.tsv")),
    )


def _hf_split_to_df(split):
    texts = []
    for title, body in zip(split["title"], split["text"]):
        title = title.strip() if isinstance(title, str) else ""
        body = body.strip() if isinstance(body, str) else ""
        texts.append((title + ". " + body).strip())
    return pd.DataFrame({"statement": texts, "y": list(split["label"])})


def load_fake_news():
    from datasets import load_dataset
    ds = load_dataset("GonzaloA/fake_news")
    return (
        _hf_split_to_df(ds["train"]),
        _hf_split_to_df(ds["validation"]),
        _hf_split_to_df(ds["test"]),
    )


def load(dataset: str | None = None):
    dataset = (dataset or DEFAULT).lower()
    if dataset == "liar":
        return load_liar()
    if dataset in ("fake_news", "gonzaloa", "articles"):
        return load_fake_news()
    raise ValueError(f"unknown dataset {dataset!r}")


if __name__ == "__main__":
    print("dataset:", DEFAULT)
    tr, va, te = load()
    print(f"train {len(tr)}  valid {len(va)}  test {len(te)}")
    print("label counts (train):", tr["y"].value_counts().to_dict())
    print("avg chars per text (train):", int(tr["statement"].str.len().mean()))
