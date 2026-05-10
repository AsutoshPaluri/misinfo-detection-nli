"""Stage 3: fine-tune DistilBERT locally on LIAR binary (no API key).

Uses HuggingFace transformers with Apple MPS when available. Saves the
fine-tuned model and tokenizer to models/stage3_distilbert/.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.append(os.path.dirname(__file__))
from utils.data_loader import load, DEFAULT

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(__file__)
MODELS_DIR = os.path.join(ROOT, "models", "stage3_llm")
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DATASET = DEFAULT
MODEL_NAME = os.environ.get("LLM_MODEL", "roberta-base")
MAX_LEN = int(os.environ.get("MAX_LEN", "256"))
BATCH = int(os.environ.get("BATCH", "16"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
LR = float(os.environ.get("LR", "2e-5"))
SEED = 42


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(
            list(texts), truncation=True, padding="max_length",
            max_length=MAX_LEN, return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "labels": self.labels[i],
        }


def device_of_choice():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_epoch(model, loader, optim, sched, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    iterator = tqdm(loader, desc="train" if train else "eval", leave=False)
    for batch in iterator:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            out = model(**batch)
            loss = out.loss
            if train:
                loss.backward()
                optim.step()
                sched.step()
                optim.zero_grad()
        total_loss += loss.item() * batch["labels"].size(0)
        preds = out.logits.argmax(dim=-1).detach().cpu().numpy()
        all_preds.append(preds)
        all_labels.append(batch["labels"].detach().cpu().numpy())
    preds = np.concatenate(all_preds) if all_preds else np.array([])
    labels = np.concatenate(all_labels) if all_labels else np.array([])
    return total_loss / max(len(labels), 1), preds, labels


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train, valid, test = load()
    device = device_of_choice()
    print(f"dataset: {DATASET}   model: {MODEL_NAME}   device: {device}   max_len: {MAX_LEN}   batch: {BATCH}   epochs: {EPOCHS}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)

    train_ds = TextDataset(train["statement"], train["y"], tokenizer)
    val_ds = TextDataset(valid["statement"], valid["y"], tokenizer)
    test_ds = TextDataset(test["statement"], test["y"], tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH)
    test_loader = DataLoader(test_ds, batch_size=BATCH)

    total_steps = len(train_loader) * EPOCHS
    optim = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total_steps), total_steps)

    best_f1, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, _, _ = run_epoch(model, train_loader, optim, sched, device, train=True)
        val_loss, val_preds, val_labels = run_epoch(model, val_loader, optim, sched, device, train=False)
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        val_acc = accuracy_score(val_labels, val_preds)
        print(f"epoch {ep}  train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_macroF1={val_f1:.4f}  ({time.time()-t0:.0f}s)")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    _, test_preds, test_labels = run_epoch(model, test_loader, optim, sched, device, train=False)
    acc = accuracy_score(test_labels, test_preds)
    f1_macro = f1_score(test_labels, test_preds, average="macro")
    f1_pos = f1_score(test_labels, test_preds, pos_label=1)
    print(f"\nTEST  acc={acc:.4f}  macroF1={f1_macro:.4f}  F1(real)={f1_pos:.4f}")
    print(classification_report(test_labels, test_preds))

    model.save_pretrained(MODELS_DIR)
    tokenizer.save_pretrained(MODELS_DIR)

    result = {
        "stage": 3, "model": f"{MODEL_NAME}-finetuned",
        "dataset": DATASET,
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(f1_macro), 4),
        "f1_real": round(float(f1_pos), 4),
    }
    with open(os.path.join(RESULTS_DIR, "stage3_results.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
