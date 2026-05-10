"""Train RoBERTa on FEVER + LIAR combined for general factual claim classification.

Label mapping (consistent with existing multiclass_classifier.py):
  0 = Disinformation / Refuted    — definitively false
  1 = Misinformation / Uncertain  — partially false or unverifiable
  2 = Real / Supported            — credible, verifiable

FEVER  → SUPPORTS=2, REFUTES=0, NOT ENOUGH INFO=1
LIAR   → true/mostly-true=2, barely-true/half-true=1, false/pants-fire=0

Saves to: models/stage3_general/
"""

import os, sys, json, time, warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
from datasets import load_dataset
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.multiclass_classifier import CLASS_NAMES, load_liar_3class

warnings.filterwarnings("ignore")

ROOT     = os.path.join(os.path.dirname(__file__), "..")
SAVE_DIR = os.path.join(ROOT, "models", "stage3_general")
RES_DIR  = os.path.join(ROOT, "results")

MODEL_NAME = "roberta-base"
MAX_LEN    = 128
BATCH      = 16
EPOCHS     = 3
LR         = 2e-5
SEED       = 42
# How many FEVER examples to use (full dataset is 145K — subsample for speed)
FEVER_TRAIN_CAP = 40_000
FEVER_VAL_CAP   = 5_000

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RES_DIR,  exist_ok=True)

FEVER_LABEL_MAP = {"SUPPORTS": 2, "REFUTES": 0, "NOT ENOUGH INFO": 1}
LIAR_LABEL_MAP  = {
    "pants-fire": 0, "false": 0,
    "barely-true": 1, "half-true": 1,
    "mostly-true": 2, "true": 2,
}


# ── data loading ──────────────────────────────────────────────────────────────

def load_fever_split(split: str, cap: int):
    ds = load_dataset("copenlu/fever_gold_evidence", split=split)
    texts, labels = [], []
    for row in ds:
        lbl = FEVER_LABEL_MAP.get(row["label"])
        if lbl is None:
            continue
        texts.append(str(row["claim"]))
        labels.append(lbl)
        if len(texts) >= cap:
            break
    return texts, labels


def load_liar_split():
    train_df, valid_df, test_df = load_liar_3class()
    def _extract(df):
        return list(df["statement"]), list(df["y"])
    return _extract(train_df), _extract(valid_df), _extract(test_df)


def build_combined(fever_cap_train=FEVER_TRAIN_CAP, fever_cap_val=FEVER_VAL_CAP):
    print("Loading FEVER …")
    f_tr_x, f_tr_y = load_fever_split("train", fever_cap_train)
    f_va_x, f_va_y = load_fever_split("validation", fever_cap_val)

    print("Loading LIAR …")
    (l_tr_x, l_tr_y), (l_va_x, l_va_y), (l_te_x, l_te_y) = load_liar_split()

    train_x = f_tr_x + l_tr_x + l_va_x   # merge LIAR train+valid per original convention
    train_y = f_tr_y + l_tr_y + l_va_y
    val_x   = f_va_x
    val_y   = f_va_y
    test_x  = l_te_x
    test_y  = l_te_y

    print(f"  Train: {len(train_x):,}  (FEVER {len(f_tr_x):,} + LIAR {len(l_tr_x)+len(l_va_x):,})")
    print(f"  Val  : {len(val_x):,}  (FEVER held-out)")
    print(f"  Test : {len(test_x):,}  (LIAR test)")
    return (train_x, train_y), (val_x, val_y), (test_x, test_y)


# ── dataset / model ───────────────────────────────────────────────────────────

class ClaimDataset(Dataset):
    def __init__(self, texts, labels, tok):
        self.enc    = tok(list(texts), truncation=True, padding="max_length",
                         max_length=MAX_LEN, return_tensors="pt")
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()} | {"labels": self.labels[i]}


def get_device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available():         return torch.device("cuda")
    return torch.device("cpu")


def run_epoch(model, loader, optim, sched, dev, train=True):
    model.train() if train else model.eval()
    preds, labs = [], []
    for batch in tqdm(loader, leave=False):
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            out = model(**batch)
            if train:
                out.loss.backward()
                optim.step()
                sched.step()
                optim.zero_grad()
        preds.append(out.logits.argmax(-1).detach().cpu().numpy())
        labs.append(batch["labels"].detach().cpu().numpy())
    return np.concatenate(preds), np.concatenate(labs)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = build_combined()

    dev = get_device()
    print(f"Device: {dev}")

    tok   = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3
    ).to(dev)

    tr_ld = DataLoader(ClaimDataset(tr_x, tr_y, tok), batch_size=BATCH, shuffle=True)
    va_ld = DataLoader(ClaimDataset(va_x, va_y, tok), batch_size=BATCH)
    te_ld = DataLoader(ClaimDataset(te_x, te_y, tok), batch_size=BATCH)

    total_steps = len(tr_ld) * EPOCHS
    optim = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total_steps), total_steps)

    best_f1, best_state = -1, None
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        run_epoch(model, tr_ld, optim, sched, dev, train=True)
        preds, labs = run_epoch(model, va_ld, optim, sched, dev, train=False)
        vf1 = f1_score(labs, preds, average="macro")
        vacc = accuracy_score(labs, preds)
        print(f"Epoch {ep}  val_acc={vacc:.4f}  val_macroF1={vf1:.4f}  ({time.time()-t0:.0f}s)")
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ── evaluate on LIAR test (political claims) ──────────────────────────
    model.load_state_dict(best_state)
    print("\n── LIAR test (political claims) ──")
    preds, labs = run_epoch(model, te_ld, optim, sched, dev, train=False)
    acc = accuracy_score(labs, preds)
    f1  = f1_score(labs, preds, average="macro")
    print(f"acc={acc:.4f}  macroF1={f1:.4f}")
    print(classification_report(labs, preds, target_names=CLASS_NAMES))

    # ── evaluate on FEVER val (general factual claims) ────────────────────
    print("── FEVER val (general factual claims) ──")
    preds_f, labs_f = run_epoch(model, va_ld, optim, sched, dev, train=False)
    acc_f = accuracy_score(labs_f, preds_f)
    f1_f  = f1_score(labs_f, preds_f, average="macro")
    print(f"acc={acc_f:.4f}  macroF1={f1_f:.4f}")
    print(classification_report(labs_f, preds_f, target_names=CLASS_NAMES))

    # ── save ──────────────────────────────────────────────────────────────
    model.save_pretrained(SAVE_DIR)
    tok.save_pretrained(SAVE_DIR)
    print(f"\nModel saved to {SAVE_DIR}")

    with open(os.path.join(RES_DIR, "stage3_general_results.json"), "w") as f:
        json.dump({
            "model": f"{MODEL_NAME} fine-tuned on FEVER+LIAR",
            "training_data": "FEVER (general facts) + LIAR (political claims)",
            "liar_test_accuracy": round(float(acc),  4),
            "liar_test_macro_f1": round(float(f1),   4),
            "fever_val_accuracy":  round(float(acc_f), 4),
            "fever_val_macro_f1":  round(float(f1_f),  4),
        }, f, indent=2)


if __name__ == "__main__":
    main()
