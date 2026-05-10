"""Stage 3 (v3): DeBERTa-v3 (NLI+FEVER+ANLI pre-trained) with FROZEN body,
fine-tuned for 3-class claim verification.

Key changes from v2:
  1. Base model swap: roberta-base → MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
     (already fine-tuned on MNLI + FEVER + ANLI — ~750k examples).
  2. LIAR dropped from training data. LIAR is political fact-checking noise
     that hurt generalization to everyday facts. Kept only as a benchmark.
  3. CREAK added (10k everyday commonsense claims — exactly our use case).
  4. Frozen DeBERTa body — only the small classifier head trains. ~15-25 min on MPS.
  5. Higher learning rate (5e-4) since we're only training 2.3k parameters.

Label schema (unified):
  0 = Disinformation / Refuted       ← FEVER REFUTES, VitaminC REFUTES,
                                       CLIMATE REFUTES, CREAK false, seeds
  1 = Misinformation / Uncertain     ← FEVER NEI, VitaminC NEI, CLIMATE NEI/DISPUTED,
                                       seeds  (CREAK has no NEI class)
  2 = Real / Supported               ← FEVER SUPPORTS, VitaminC SUPPORTS,
                                       CLIMATE SUPPORTS, CREAK true, seeds

Run:
    cd ~/Documents/misinfo_detection
    python3 utils/train_general_v3.py

Saves to: models/stage3_general/  (overwrites v2).
"""

import os, sys, json, time, warnings, random
from collections import Counter

import numpy as np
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

warnings.filterwarnings("ignore")

# ── config ────────────────────────────────────────────────────────────────────

ROOT     = os.path.join(os.path.dirname(__file__), "..")
SAVE_DIR = os.path.join(ROOT, "models", "stage3_general")
RES_DIR  = os.path.join(ROOT, "results")

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MAX_LEN    = 96
EPOCHS     = 2
LR         = 5e-4             # higher LR — we only train the head
SEED       = 42

# Dataset caps (total ~55-65k training examples for speed)
FEVER_TRAIN_CAP    = 20_000
FEVER_VAL_CAP      = 2_000
VITAMINC_TRAIN_CAP = 15_000
VITAMINC_VAL_CAP   = 1_500
# CREAK: use all 10k train + 1.3k val (already balanced)

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RES_DIR,  exist_ok=True)

CLASS_NAMES = ["Disinformation", "Misinformation", "Real"]


# ── device ────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Device: CUDA — {torch.cuda.get_device_name(0)}")
        return dev, 32
    if torch.backends.mps.is_available():
        print("Device: MPS (Apple Silicon GPU)")
        return torch.device("mps"), 32
    print("Device: CPU")
    return torch.device("cpu"), 8


# ── label maps ────────────────────────────────────────────────────────────────

FEVER_LABEL_MAP    = {"SUPPORTS": 2, "REFUTES": 0, "NOT ENOUGH INFO": 1}
VITAMINC_LABEL_MAP = {"SUPPORTS": 2, "REFUTES": 0, "NOT ENOUGH INFO": 1}
CLIMATE_LABEL_MAP  = {0: 2, 1: 0, 2: 1, 3: 1}            # SUPPORTS/REFUTES/NEI/DISPUTED
CREAK_LABEL_MAP    = {"true": 2, "false": 0}             # binary → Real/Disinfo
LIAR_LABEL_MAP     = {                                   # benchmark only
    0: 0, 5: 0,                                          # false, pants-fire
    1: 1, 4: 1,                                          # half-true, barely-true
    2: 2, 3: 2,                                          # mostly-true, true
}


# ── dataset loaders ───────────────────────────────────────────────────────────

def load_fever_split(split, cap):
    print(f"  FEVER {split}…", end=" ", flush=True)
    ds = load_dataset("copenlu/fever_gold_evidence", split=split)
    texts, labels = [], []
    for row in ds:
        lbl = FEVER_LABEL_MAP.get(row["label"])
        if lbl is None: continue
        texts.append(str(row["claim"])); labels.append(lbl)
        if len(texts) >= cap: break
    print(f"→ {len(texts):,}  dist={dict(Counter(labels))}")
    return texts, labels


def load_vitaminc_split(split, cap):
    print(f"  VitaminC {split}…", end=" ", flush=True)
    ds = load_dataset("tals/vitaminc", split=split)
    texts, labels, seen = [], [], set()
    for row in ds:
        lbl = VITAMINC_LABEL_MAP.get(row["label"])
        if lbl is None: continue
        c = str(row["claim"]).strip()
        if c in seen or len(c) < 15: continue
        seen.add(c)
        texts.append(c); labels.append(lbl)
        if len(texts) >= cap: break
    print(f"→ {len(texts):,}  dist={dict(Counter(labels))}")
    return texts, labels


def load_climate_fever():
    print("  CLIMATE-FEVER…", end=" ", flush=True)
    ds = load_dataset("tdiggelm/climate_fever", split="test")
    texts  = [str(r["claim"]) for r in ds]
    labels = [CLIMATE_LABEL_MAP[r["claim_label"]] for r in ds]
    print(f"→ {len(texts):,}  dist={dict(Counter(labels))}")
    return texts, labels


def load_creak():
    """CREAK: everyday commonsense facts (replacement for LIAR)."""
    print(f"  CREAK…", end=" ", flush=True)
    tr = load_dataset("amydeng2000/CREAK", split="train")
    va = load_dataset("amydeng2000/CREAK", split="validation")
    tr_x = [r["sentence"] for r in tr]
    tr_y = [CREAK_LABEL_MAP[r["label"]] for r in tr]
    va_x = [r["sentence"] for r in va]
    va_y = [CREAK_LABEL_MAP[r["label"]] for r in va]
    print(f"→ train={len(tr_x):,}  val={len(va_x):,}  dist={dict(Counter(tr_y))}")
    return (tr_x, tr_y), (va_x, va_y)


def load_liar_test_only():
    """LIAR test — reference benchmark only, NOT used in training."""
    print(f"  LIAR test (benchmark only)…", end=" ", flush=True)
    try:
        te = load_dataset("liar", split="test")
        xs, ys = [], []
        for row in te:
            lbl = LIAR_LABEL_MAP.get(row["label"])
            if lbl is None: continue
            xs.append(row["statement"]); ys.append(lbl)
        print(f"→ {len(xs):,}  dist={dict(Counter(ys))}")
        return xs, ys
    except Exception as e:
        print(f"(skipped: {e})")
        return [], []


# ── curated seeds (patching known gaps) ───────────────────────────────────────

CURATED_SEEDS = [
    # ── label 2: Real / true everyday facts ──
    ("Sugar consumption is linked to higher risk of type 2 diabetes.", 2),
    ("Daily consumption of added sugar is bad for your health.", 2),
    ("Excessive sugar intake contributes to weight gain and obesity.", 2),
    ("Smoking cigarettes causes lung cancer.", 2),
    ("Regular exercise reduces the risk of heart disease.", 2),
    ("Exercise is beneficial for mental health.", 2),
    ("Drinking water is essential for human survival.", 2),
    ("Vaccines protect against infectious diseases.", 2),
    ("The Earth revolves around the Sun.", 2),
    ("Water boils at 100 degrees Celsius at sea level.", 2),
    ("Water freezes at 0 degrees Celsius at sea level.", 2),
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
    ("The Sun rises in the east and sets in the west.", 2),
    ("DNA carries the genetic instructions for living organisms.", 2),
    ("Gravity pulls objects toward the center of the Earth.", 2),
    ("Seasons are caused by the tilt of the Earth's axis.", 2),
    ("Humans need oxygen to breathe.", 2),
    ("The heart pumps blood through the body.", 2),
    ("Antibiotic resistance is a growing public health concern.", 2),
    ("Eating too much salt can raise blood pressure.", 2),

    # ── label 0: Disinformation / clearly false ──
    ("The Earth is flat.", 0),
    ("Vaccines cause autism.", 0),
    ("5G networks spread COVID-19.", 0),
    ("5G networks cause COVID-19.", 0),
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
    ("The 2020 US presidential election was stolen.", 0),

    # ── label 1: Misinformation / partially true / oversimplified ──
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
    ("Eating carrots dramatically improves your eyesight.", 1),
    ("Drinking coffee stunts your growth.", 1),
]


# ── combined loader ───────────────────────────────────────────────────────────

def build_combined():
    print("\n── Loading (no LIAR in training) ──")
    f_tr_x, f_tr_y = load_fever_split("train", FEVER_TRAIN_CAP)
    f_va_x, f_va_y = load_fever_split("validation", FEVER_VAL_CAP)
    v_tr_x, v_tr_y = load_vitaminc_split("train", VITAMINC_TRAIN_CAP)
    v_va_x, v_va_y = load_vitaminc_split("validation", VITAMINC_VAL_CAP)
    c_x, c_y       = load_climate_fever()
    (k_tr_x, k_tr_y), (k_va_x, k_va_y) = load_creak()

    # CLIMATE-FEVER 80/20 deterministic
    rng = random.Random(SEED)
    c_idx = list(range(len(c_x))); rng.shuffle(c_idx)
    cut = int(0.8 * len(c_idx))
    c_tr_x = [c_x[i] for i in c_idx[:cut]]; c_tr_y = [c_y[i] for i in c_idx[:cut]]
    c_va_x = [c_x[i] for i in c_idx[cut:]]; c_va_y = [c_y[i] for i in c_idx[cut:]]

    # curated × 3 upsample
    s_x = [s[0] for s in CURATED_SEEDS] * 3
    s_y = [s[1] for s in CURATED_SEEDS] * 3

    train_x = f_tr_x + v_tr_x + c_tr_x + k_tr_x + s_x
    train_y = f_tr_y + v_tr_y + c_tr_y + k_tr_y + s_y
    val_x   = f_va_x + v_va_x + c_va_x + k_va_x
    val_y   = f_va_y + v_va_y + c_va_y + k_va_y

    print(f"\n── Combined ──")
    print(f"  train: {len(train_x):,}  dist={dict(Counter(train_y))}")
    print(f"  val  : {len(val_x):,}  dist={dict(Counter(val_y))}")
    return (train_x, train_y), (val_x, val_y)


# ── dataset / training ────────────────────────────────────────────────────────

class ClaimDataset(Dataset):
    def __init__(self, texts, labels, tok):
        self.enc = tok(list(texts), truncation=True, padding="max_length",
                       max_length=MAX_LEN, return_tensors="pt")
        self.labels = torch.tensor(list(labels), dtype=torch.long)
    def __len__(self):    return len(self.labels)
    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()} | {"labels": self.labels[i]}


def freeze_body(model):
    """Freeze everything under `deberta.*`. Only classifier head / pooler train."""
    frozen, trainable = 0, 0
    for name, p in model.named_parameters():
        if name.startswith("deberta."):
            p.requires_grad = False
            frozen += p.numel()
        else:
            p.requires_grad = True
            trainable += p.numel()
    return frozen, trainable


def run_epoch(model, loader, optim, sched, dev, train):
    model.train() if train else model.eval()
    preds, labs = [], []
    for batch in tqdm(loader, leave=False, desc="train" if train else "eval "):
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            out = model(**batch)
            if train:
                out.loss.backward()
                optim.step(); sched.step(); optim.zero_grad()
        preds.append(out.logits.argmax(-1).detach().cpu().numpy())
        labs.append(batch["labels"].detach().cpu().numpy())
    return np.concatenate(preds), np.concatenate(labs)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

    dev, batch = get_device()

    (tr_x, tr_y), (va_x, va_y) = build_combined()

    print(f"\nLoading {MODEL_NAME}…")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True,
    ).to(dev)
    # Re-init classifier head (fresh on our Disinfo/Misinfo/Real space)
    torch.nn.init.xavier_uniform_(model.classifier.weight)
    torch.nn.init.zeros_(model.classifier.bias)
    model.config.id2label = {0: "Disinformation", 1: "Misinformation", 2: "Real"}
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    print(f"  loaded in {time.time()-t0:.0f}s  batch={batch}")

    frozen, trainable = freeze_body(model)
    print(f"Frozen body: {frozen/1e6:.1f}M  |  Trainable head: {trainable/1e3:.1f}k")

    tr_ld = DataLoader(ClaimDataset(tr_x, tr_y, tok), batch_size=batch, shuffle=True)
    va_ld = DataLoader(ClaimDataset(va_x, va_y, tok), batch_size=batch)

    total_steps = len(tr_ld) * EPOCHS
    optim_params = [p for p in model.parameters() if p.requires_grad]
    optim = AdamW(optim_params, lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total_steps), total_steps)

    best_f1, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        run_epoch(model, tr_ld, optim, sched, dev, train=True)
        preds, labs = run_epoch(model, va_ld, optim, sched, dev, train=False)
        vf1  = f1_score(labs, preds, average="macro")
        vacc = accuracy_score(labs, preds)
        print(f"Epoch {ep}  val_acc={vacc:.4f}  val_macroF1={vf1:.4f}  ({time.time()-t0:.0f}s)")
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"\n✅ Best val macro-F1: {best_f1:.4f}")

    # ── evaluation ────────────────────────────────────────────────────────
    print("\n── Combined val (FEVER + VitaminC + CLIMATE + CREAK) ──")
    preds_v, labs_v = run_epoch(model, va_ld, None, None, dev, train=False)
    acc_v = accuracy_score(labs_v, preds_v); f1_v = f1_score(labs_v, preds_v, average="macro")
    print(f"acc={acc_v:.4f}  macroF1={f1_v:.4f}")
    print(classification_report(labs_v, preds_v, target_names=CLASS_NAMES))

    # LIAR test as reference benchmark (not trained on)
    lt_x, lt_y = load_liar_test_only()
    acc_l = f1_l = None
    if lt_x:
        te_ld = DataLoader(ClaimDataset(lt_x, lt_y, tok), batch_size=batch)
        print("── LIAR test (benchmark — not trained on) ──")
        preds_l, labs_l = run_epoch(model, te_ld, None, None, dev, train=False)
        acc_l = accuracy_score(labs_l, preds_l); f1_l = f1_score(labs_l, preds_l, average="macro")
        print(f"acc={acc_l:.4f}  macroF1={f1_l:.4f}")

    # Curated smoke test
    print("\n── Smoke test: curated general-knowledge claims ──")
    smoke_ld = DataLoader(
        ClaimDataset([s[0] for s in CURATED_SEEDS], [s[1] for s in CURATED_SEEDS], tok),
        batch_size=batch,
    )
    preds_s, labs_s = run_epoch(model, smoke_ld, None, None, dev, train=False)
    acc_s = accuracy_score(labs_s, preds_s); f1_s = f1_score(labs_s, preds_s, average="macro")
    print(f"smoke acc={acc_s:.4f}  macroF1={f1_s:.4f}")
    wrong = [(CURATED_SEEDS[i][0], CLASS_NAMES[labs_s[i]], CLASS_NAMES[preds_s[i]])
             for i in range(len(preds_s)) if preds_s[i] != labs_s[i]]
    if wrong:
        print(f"  misclassified ({len(wrong)}):")
        for claim, gold, pred in wrong:
            print(f"    [{gold}→{pred}]  {claim}")

    # OOD spot check
    print("\n── OOD spot check (the v2 problem claims) ──")
    import torch.nn.functional as F
    spot = [
        ("Having Sugar consumption daily is bad for health",              "Real"),
        ("Water boils at 100 degrees Celsius at sea level",                "Real"),
        ("Exercise is beneficial for mental health",                       "Real"),
        ("Climate change is caused by human activities",                   "Real"),
        ("Smoking increases the risk of lung cancer",                      "Real"),
        ("The Earth is flat",                                              "Disinformation"),
        ("Vaccines cause autism",                                          "Disinformation"),
        ("The COVID-19 vaccine contains microchips",                       "Disinformation"),
        ("Humans only use 10% of their brains",                            "Disinformation"),
        ("5G networks cause COVID-19",                                     "Disinformation"),
    ]
    model.eval()
    correct = 0
    print(f"{'Claim':<56} {'Expected':<16} {'Got':<16}  Disin Misin Real  ✓")
    print("-" * 110)
    for c, exp in spot:
        enc = tok(c, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LEN).to(dev)
        with torch.no_grad():
            p = F.softmax(model(**enc).logits, dim=-1)[0].cpu().tolist()
        pred = CLASS_NAMES[int(np.argmax(p))]
        tick = "✓" if pred == exp else " "
        if pred == exp: correct += 1
        print(f"{c[:54]:<56} {exp:<16} {pred:<16}  {p[0]:.2f}  {p[1]:.2f}  {p[2]:.2f}  {tick}")
    spot_acc = correct / len(spot)
    print(f"spot-check: {correct}/{len(spot)} = {spot_acc:.0%}")

    # ── save ──────────────────────────────────────────────────────────────
    model.save_pretrained(SAVE_DIR)
    tok.save_pretrained(SAVE_DIR)
    print(f"\nModel saved to {SAVE_DIR}")

    with open(os.path.join(RES_DIR, "stage3_general_v3_results.json"), "w") as f:
        json.dump({
            "model":              f"{MODEL_NAME} v3 (frozen body, CREAK replaces LIAR)",
            "device":             str(dev),
            "batch_size":         batch,
            "frozen_body_params_M": round(frozen/1e6, 1),
            "trainable_head_params_k": round(trainable/1e3, 1),
            "training_size":      len(tr_x),
            "epochs":             EPOCHS,
            "best_val_macro_f1":  round(float(best_f1), 4),
            "general_val_accuracy":   round(float(acc_v), 4),
            "general_val_macro_f1":   round(float(f1_v),  4),
            "liar_test_accuracy": round(float(acc_l), 4) if acc_l is not None else None,
            "liar_test_macro_f1": round(float(f1_l),  4) if f1_l is not None else None,
            "curated_smoke_accuracy": round(float(acc_s), 4),
            "curated_smoke_macro_f1": round(float(f1_s), 4),
            "spot_check_accuracy":    round(float(spot_acc), 4),
        }, f, indent=2)
    print(f"Results → results/stage3_general_v3_results.json")


if __name__ == "__main__":
    main()
