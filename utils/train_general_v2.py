"""Stage 3 (v2): RoBERTa fine-tuned on FEVER + LIAR + VitaminC + CLIMATE-FEVER + curated seeds.

Goal: fix the v1 failure where everyday general-knowledge claims (e.g. "Sugar is bad
for you") were mis-classified because training data was limited to Wikipedia-style
FEVER claims + political LIAR claims.

Label schema (unified, consistent with multiclass_classifier.py):
  0 = Disinformation / Refuted   — definitively false
  1 = Misinformation / Uncertain — partially false or unverifiable
  2 = Real / Supported           — credible, verifiable

Saves to: models/stage3_general/  (overwrites v1).
"""

import os, sys, json, time, warnings, random
from collections import Counter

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
from sklearn.utils.class_weight import compute_class_weight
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

# Per-dataset caps (keeps training under ~60 min on MPS).
FEVER_TRAIN_CAP    = 30_000
FEVER_VAL_CAP      = 3_000
VITAMINC_TRAIN_CAP = 25_000
VITAMINC_VAL_CAP   = 2_000

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RES_DIR,  exist_ok=True)


# ── label maps ────────────────────────────────────────────────────────────────

FEVER_LABEL_MAP = {"SUPPORTS": 2, "REFUTES": 0, "NOT ENOUGH INFO": 1}
# VitaminC uses the same string labels as FEVER
VITAMINC_LABEL_MAP = {"SUPPORTS": 2, "REFUTES": 0, "NOT ENOUGH INFO": 1}
# CLIMATE-FEVER: 0=SUPPORTS, 1=REFUTES, 2=NOT_ENOUGH_INFO, 3=DISPUTED
CLIMATE_LABEL_MAP = {0: 2, 1: 0, 2: 1, 3: 1}


# ── data loaders ──────────────────────────────────────────────────────────────

def load_fever_split(split, cap):
    print(f"  loading FEVER {split}…")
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
    print(f"    → {len(texts):,}  dist={dict(Counter(labels))}")
    return texts, labels


def load_vitaminc_split(split, cap):
    print(f"  loading VitaminC {split}…")
    ds = load_dataset("tals/vitaminc", split=split)
    texts, labels, seen = [], [], set()
    # VitaminC has many near-duplicate claim/revision pairs — dedup on claim text
    for row in ds:
        lbl = VITAMINC_LABEL_MAP.get(row["label"])
        if lbl is None:
            continue
        claim = str(row["claim"]).strip()
        if claim in seen or len(claim) < 15:
            continue
        seen.add(claim)
        texts.append(claim)
        labels.append(lbl)
        if len(texts) >= cap:
            break
    print(f"    → {len(texts):,}  dist={dict(Counter(labels))}")
    return texts, labels


def load_climate_fever():
    print("  loading CLIMATE-FEVER (all)…")
    ds = load_dataset("tdiggelm/climate_fever", split="test")
    texts = [str(r["claim"]) for r in ds]
    labels = [CLIMATE_LABEL_MAP[r["claim_label"]] for r in ds]
    print(f"    → {len(texts):,}  dist={dict(Counter(labels))}")
    return texts, labels


def load_liar():
    print("  loading LIAR (all)…")
    train_df, valid_df, test_df = load_liar_3class()
    def _x(df): return list(df["statement"]), list(df["y"])
    (tr_x, tr_y) = _x(train_df)
    (va_x, va_y) = _x(valid_df)
    (te_x, te_y) = _x(test_df)
    print(f"    → train={len(tr_x):,}  val={len(va_x):,}  test={len(te_x):,}")
    return (tr_x, tr_y), (va_x, va_y), (te_x, te_y)


# ── curated seed set ──────────────────────────────────────────────────────────
# Hand-written general-knowledge claims covering health, science, everyday facts.
# These directly address the failure mode: model had never seen simple everyday
# factual language like "Sugar is bad for you" or "Water is wet".
# Keep balanced across 3 classes.

CURATED_SEEDS = [
    # ── label 2: Real / True general-knowledge facts ─────────────────────
    ("Sugar consumption is linked to higher risk of type 2 diabetes.", 2),
    ("Daily consumption of added sugar is bad for your health.", 2),
    ("Excessive sugar intake contributes to weight gain and obesity.", 2),
    ("Smoking cigarettes causes lung cancer.", 2),
    ("Regular exercise reduces the risk of heart disease.", 2),
    ("Drinking water is essential for human survival.", 2),
    ("Vaccines protect against infectious diseases.", 2),
    ("The Earth revolves around the Sun.", 2),
    ("Water boils at 100 degrees Celsius at sea level.", 2),
    ("Humans need vitamin C to prevent scurvy.", 2),
    ("A balanced diet includes fruits, vegetables, and whole grains.", 2),
    ("High blood pressure increases the risk of stroke.", 2),
    ("Antibiotics are used to treat bacterial infections, not viral ones.", 2),
    ("Climate change is driven primarily by human activity.", 2),
    ("The human body is made up of approximately 60 percent water.", 2),
    ("Regular dental checkups help prevent tooth decay.", 2),
    ("Wearing a seatbelt reduces the risk of injury in a car crash.", 2),
    ("Sleep deprivation impairs cognitive function.", 2),
    ("Photosynthesis converts sunlight into chemical energy in plants.", 2),
    ("Earthquakes are caused by movement of tectonic plates.", 2),
    ("The moon orbits the Earth.", 2),
    ("Eating too much saturated fat raises cholesterol levels.", 2),
    ("Hand washing reduces the spread of germs.", 2),
    ("Diabetes can lead to complications if left untreated.", 2),
    ("The speed of light is approximately 300,000 kilometers per second.", 2),

    # ── label 0: Disinformation / clearly false ──────────────────────────
    ("The Earth is flat.", 0),
    ("Vaccines cause autism.", 0),
    ("5G networks spread COVID-19.", 0),
    ("Drinking bleach cures COVID-19.", 0),
    ("The moon landing was a hoax staged by NASA.", 0),
    ("Humans only use 10 percent of their brain.", 0),
    ("Climate change is a hoax invented by scientists.", 0),
    ("Dinosaurs and humans lived at the same time.", 0),
    ("The Great Wall of China is visible from space with the naked eye.", 0),
    ("Eating carrots gives you perfect night vision.", 0),
    ("Sugar causes hyperactivity in children.", 0),
    ("Microwaving food destroys all its nutrients.", 0),
    ("Cracking your knuckles causes arthritis.", 0),
    ("Shaving makes your hair grow back thicker.", 0),
    ("Lightning never strikes the same place twice.", 0),
    ("The COVID-19 vaccine contains microchips for tracking.", 0),
    ("Bats are blind.", 0),
    ("You lose most of your body heat through your head.", 0),
    ("Goldfish have a memory span of only three seconds.", 0),
    ("Chameleons change color to match their surroundings.", 0),

    # ── label 1: Misinformation / partially true / oversimplified ───────
    ("Coffee is bad for your health.", 1),
    ("All fats are bad for you.", 1),
    ("Cold weather makes you catch a cold.", 1),
    ("Sugar is the only cause of obesity.", 1),
    ("Detox diets cleanse toxins from your body.", 1),
    ("Eating fat makes you fat.", 1),
    ("Carbs are always bad for weight loss.", 1),
    ("Eggs are bad for your cholesterol.", 1),
    ("You need to drink eight glasses of water a day.", 1),
    ("Natural sugar is always healthier than processed sugar.", 1),
    ("Organic food is always more nutritious than non-organic.", 1),
    ("You should starve a fever and feed a cold.", 1),
    ("Gluten is harmful for everyone.", 1),
    ("Reading in dim light damages your eyesight permanently.", 1),
    ("Chewing gum stays in your stomach for seven years.", 1),
]


# ── combined loader ───────────────────────────────────────────────────────────

def build_combined():
    print("── Loading datasets ──")

    f_tr_x, f_tr_y = load_fever_split("train", FEVER_TRAIN_CAP)
    f_va_x, f_va_y = load_fever_split("validation", FEVER_VAL_CAP)

    v_tr_x, v_tr_y = load_vitaminc_split("train", VITAMINC_TRAIN_CAP)
    v_va_x, v_va_y = load_vitaminc_split("validation", VITAMINC_VAL_CAP)

    c_x, c_y = load_climate_fever()
    # 80/20 climate split  (deterministic)
    rng = random.Random(SEED)
    c_idx = list(range(len(c_x)))
    rng.shuffle(c_idx)
    cut = int(0.8 * len(c_idx))
    c_tr_x = [c_x[i] for i in c_idx[:cut]]
    c_tr_y = [c_y[i] for i in c_idx[:cut]]
    c_va_x = [c_x[i] for i in c_idx[cut:]]
    c_va_y = [c_y[i] for i in c_idx[cut:]]

    (l_tr_x, l_tr_y), (l_va_x, l_va_y), (l_te_x, l_te_y) = load_liar()

    # curated seeds (full, upsampled 3× so the model really sees them)
    s_x = [s[0] for s in CURATED_SEEDS] * 3
    s_y = [s[1] for s in CURATED_SEEDS] * 3

    train_x = f_tr_x + v_tr_x + c_tr_x + l_tr_x + l_va_x + s_x
    train_y = f_tr_y + v_tr_y + c_tr_y + l_tr_y + l_va_y + s_y

    val_x = f_va_x + v_va_x + c_va_x
    val_y = f_va_y + v_va_y + c_va_y

    test_x, test_y = l_te_x, l_te_y

    print(f"\n── Combined ──")
    print(f"  train: {len(train_x):,}  dist={dict(Counter(train_y))}")
    print(f"  val  : {len(val_x):,}  dist={dict(Counter(val_y))}")
    print(f"  test : {len(test_x):,}  (LIAR test)  dist={dict(Counter(test_y))}")

    return (train_x, train_y), (val_x, val_y), (test_x, test_y)


# ── dataset class ─────────────────────────────────────────────────────────────

class ClaimDataset(Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok(list(texts), truncation=True, padding="max_length",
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


def run_epoch(model, loader, optim, sched, dev, train, class_weights=None):
    model.train() if train else model.eval()
    preds, labs = [], []
    total_loss = 0.0
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights) if class_weights is not None else None

    for batch in tqdm(loader, leave=False, desc="train" if train else "eval"):
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            out = model(**batch)
            if loss_fn is not None and train:
                loss = loss_fn(out.logits, batch["labels"])
            else:
                loss = out.loss
            if train:
                loss.backward()
                optim.step()
                sched.step()
                optim.zero_grad()
        total_loss += float(loss.item())
        preds.append(out.logits.argmax(-1).detach().cpu().numpy())
        labs.append(batch["labels"].detach().cpu().numpy())
    return (
        np.concatenate(preds),
        np.concatenate(labs),
        total_loss / max(1, len(loader)),
    )


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = build_combined()

    dev = get_device()
    print(f"\nDevice: {dev}")

    tok   = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3
    ).to(dev)

    # ── class weighting (counteract dataset imbalance) ────────────────────
    cw = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=np.array(tr_y))
    class_weights = torch.tensor(cw, dtype=torch.float32).to(dev)
    print(f"Class weights: {cw.tolist()}")

    tr_ld = DataLoader(ClaimDataset(tr_x, tr_y, tok), batch_size=BATCH, shuffle=True)
    va_ld = DataLoader(ClaimDataset(va_x, va_y, tok), batch_size=BATCH)
    te_ld = DataLoader(ClaimDataset(te_x, te_y, tok), batch_size=BATCH)

    total_steps = len(tr_ld) * EPOCHS
    optim = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total_steps), total_steps)

    best_f1, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        run_epoch(model, tr_ld, optim, sched, dev, train=True, class_weights=class_weights)
        preds, labs, _ = run_epoch(model, va_ld, optim, sched, dev, train=False)
        vf1  = f1_score(labs, preds, average="macro")
        vacc = accuracy_score(labs, preds)
        print(f"Epoch {ep}  val_acc={vacc:.4f}  val_macroF1={vf1:.4f}  ({time.time()-t0:.0f}s)")
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # restore best
    model.load_state_dict(best_state)

    # ── evaluate on LIAR test (political claims) ──────────────────────────
    print("\n── LIAR test (political claims) ──")
    preds, labs, _ = run_epoch(model, te_ld, optim, sched, dev, train=False)
    acc_l = accuracy_score(labs, preds)
    f1_l  = f1_score(labs, preds, average="macro")
    print(f"acc={acc_l:.4f}  macroF1={f1_l:.4f}")
    print(classification_report(labs, preds, target_names=CLASS_NAMES))

    # ── evaluate on held-out val (FEVER + VitaminC + CLIMATE) ────────────
    print("── Combined val (general claims) ──")
    preds_v, labs_v, _ = run_epoch(model, va_ld, optim, sched, dev, train=False)
    acc_v = accuracy_score(labs_v, preds_v)
    f1_v  = f1_score(labs_v, preds_v, average="macro")
    print(f"acc={acc_v:.4f}  macroF1={f1_v:.4f}")
    print(classification_report(labs_v, preds_v, target_names=CLASS_NAMES))

    # ── smoke test on the sugar-example-style claims ─────────────────────
    print("── Smoke test: curated general-knowledge claims ──")
    smoke_ld = DataLoader(
        ClaimDataset([s[0] for s in CURATED_SEEDS], [s[1] for s in CURATED_SEEDS], tok),
        batch_size=BATCH,
    )
    preds_s, labs_s, _ = run_epoch(model, smoke_ld, optim, sched, dev, train=False)
    acc_s = accuracy_score(labs_s, preds_s)
    f1_s  = f1_score(labs_s, preds_s, average="macro")
    print(f"smoke acc={acc_s:.4f}  macroF1={f1_s:.4f}")
    wrong = [(CURATED_SEEDS[i][0], CLASS_NAMES[labs_s[i]], CLASS_NAMES[preds_s[i]])
             for i in range(len(preds_s)) if preds_s[i] != labs_s[i]]
    if wrong:
        print(f"  misclassified ({len(wrong)}):")
        for claim, gold, pred in wrong[:10]:
            print(f"    [{gold}→{pred}]  {claim}")

    # ── save ──────────────────────────────────────────────────────────────
    model.save_pretrained(SAVE_DIR)
    tok.save_pretrained(SAVE_DIR)
    print(f"\nModel saved to {SAVE_DIR}")

    with open(os.path.join(RES_DIR, "stage3_general_v2_results.json"), "w") as f:
        json.dump({
            "model":           f"{MODEL_NAME} v2 (FEVER+LIAR+VitaminC+CLIMATE-FEVER+seeds)",
            "training_size":   len(tr_x),
            "class_weights":   cw.tolist(),
            "liar_test_accuracy":   round(float(acc_l), 4),
            "liar_test_macro_f1":   round(float(f1_l),  4),
            "general_val_accuracy": round(float(acc_v), 4),
            "general_val_macro_f1": round(float(f1_v),  4),
            "curated_smoke_accuracy": round(float(acc_s), 4),
            "curated_smoke_macro_f1": round(float(f1_s), 4),
        }, f, indent=2)
    print(f"Results → {RES_DIR}/stage3_general_v2_results.json")


if __name__ == "__main__":
    main()
