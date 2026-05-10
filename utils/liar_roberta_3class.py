"""Fine-tune RoBERTa on LIAR 3-class (Real / Misinformation / Disinformation).
Runs on MPS/CPU. Saves to models/stage3c_liar_roberta/.
"""
import os, sys, json, time, warnings
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.multiclass_classifier import load_liar_3class, CLASS_NAMES

warnings.filterwarnings("ignore")
ROOT      = os.path.join(os.path.dirname(__file__), "..")
SAVE_DIR  = os.path.join(ROOT, "models", "stage3c_liar_roberta")
RES_DIR   = os.path.join(ROOT, "results")

MODEL_NAME = "roberta-base"
MAX_LEN, BATCH, EPOCHS, LR, SEED = 128, 16, 3, 2e-5, 42
os.makedirs(SAVE_DIR, exist_ok=True)


class TextDS(Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok(list(texts), truncation=True, padding="max_length",
                       max_length=MAX_LEN, return_tensors="pt")
        self.labels = torch.tensor(list(labels), dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()} | {"labels": self.labels[i]}


def device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available():         return torch.device("cuda")
    return torch.device("cpu")


def run(model, loader, optim, sched, dev, train=True):
    model.train() if train else model.eval()
    preds, labs = [], []
    for b in tqdm(loader, leave=False):
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.set_grad_enabled(train):
            out = model(**b)
            if train:
                out.loss.backward(); optim.step(); sched.step(); optim.zero_grad()
        preds.append(out.logits.argmax(-1).detach().cpu().numpy())
        labs.append(b["labels"].detach().cpu().numpy())
    return np.concatenate(preds), np.concatenate(labs)


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    train, valid, test = load_liar_3class()
    dev = device(); print("device:", dev)

    tok   = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3).to(dev)

    tr_ds = TextDS(train["statement"], train["y"], tok)
    va_ds = TextDS(valid["statement"], valid["y"], tok)
    te_ds = TextDS(test["statement"],  test["y"],  tok)
    tr_ld = DataLoader(tr_ds, batch_size=BATCH, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=BATCH)
    te_ld = DataLoader(te_ds, batch_size=BATCH)

    steps = len(tr_ld) * EPOCHS
    optim = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * steps), steps)

    best_f1, best_state = -1, None
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        run(model, tr_ld, optim, sched, dev, train=True)
        preds, labs = run(model, va_ld, optim, sched, dev, train=False)
        vf1 = f1_score(labs, preds, average="macro")
        print(f"epoch {ep}  val_macroF1={vf1:.4f}  ({time.time()-t0:.0f}s)")
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    preds, labs = run(model, te_ld, optim, sched, dev, train=False)
    acc = accuracy_score(labs, preds)
    f1  = f1_score(labs, preds, average="macro")
    print(f"\nTEST  acc={acc:.4f}  macroF1={f1:.4f}")
    print(classification_report(labs, preds, target_names=CLASS_NAMES))

    model.save_pretrained(SAVE_DIR); tok.save_pretrained(SAVE_DIR)
    with open(os.path.join(RES_DIR, "stage3c_results.json"), "w") as f:
        json.dump({"model": f"{MODEL_NAME}-3class-LIAR",
                   "accuracy": round(float(acc), 4),
                   "macro_f1": round(float(f1), 4)}, f, indent=2)

if __name__ == "__main__":
    main()
