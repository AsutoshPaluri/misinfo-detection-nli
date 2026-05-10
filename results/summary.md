# Model Performance Summary

Two datasets evaluated:
- **GonzaloA/fake_news** — 32 470 train / 8 117 test long-form news articles (binary real/fake)
- **LIAR** (historical) — 10 269 train / 1 283 test short political claims (harder benchmark)

---

## GonzaloA/fake_news  (test n = 8 117)

| Stage | Model | Accuracy | Macro F1 | F1 (real) |
|-------|-------|:--------:|:--------:|:---------:|
| **1** | LinearSVM (TF-IDF) | 0.9819 | 0.9818 | 0.9830 |
| 1 | LogisticRegression (TF-IDF) | 0.9768 | 0.9767 | 0.9782 |
| 1 | RandomForest (TF-IDF) | 0.9770 | 0.9769 | 0.9782 |
| 1 | MultinomialNB (TF-IDF) | 0.9437 | 0.9435 | 0.9471 |
| **2** | RandomForest (linguistic only) | 0.9224 | 0.9222 | 0.9263 |
| 2 | GBDT (linguistic only) | 0.9186 | 0.9182 | 0.9238 |
| 2 | LogReg (linguistic only) | 0.9032 | 0.9025 | 0.9105 |
| **3** | **RoBERTa-base (fine-tuned, local, no API)** | **0.9853** | **0.9853** | **0.9863** |
| **4** | **Stacked ensemble (TF-IDF + Linguistic + RoBERTa)** | **0.9851** | **0.9850** | **0.9860** |

---

## LIAR binary  (test n = 1 283) — prior run for comparison

| Stage | Model | Accuracy | Macro F1 |
|-------|-------|:--------:|:--------:|
| 1 | LogisticRegression (TF-IDF) | 0.6329 | 0.6137 |
| 2 | LogReg (linguistic only) | 0.6048 | 0.5673 |
| 3 | DistilBERT (fine-tuned, local) | 0.6500 | 0.6320 |
| 4 | Stacked ensemble | 0.6368 | 0.6308 |

---

## Key findings

1. **Dataset is the biggest lever.** Switching from LIAR short-claims to full
   articles raised Stage 1 macro-F1 from 0.61 → 0.98.  Article-level text
   carries far richer lexical and stylistic signals.

2. **Linguistic features shine on long text.** Stage 2 jumped from 0.57 to
   0.92 macro-F1.  Readability scores, sentence-length distributions, and
   lexical-diversity profiles diverge sharply between Reuters-style reporting
   and low-quality clickbait.

3. **RoBERTa-base > DistilBERT.** With 2× the parameters and dynamic-masking
   pre-training, RoBERTa pushed Stage 3 from 0.65 → 0.9853.  Both run fully
   locally — no API key required.

4. **Ensemble (Stage 4) matches RoBERTa alone on this dataset**, confirming
   the LLM captures most of the signal.  On a harder/noisier dataset the
   linguistic and TF-IDF branches would contribute more.

---

## How to reproduce

```bash
python3 stage1_baseline.py
python3 stage2_linguistic.py
python3 stage3_llm.py
python3 stage4_integration.py
python3 -m streamlit run app/streamlit_app.py
```
