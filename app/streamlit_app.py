"""Stage 5: Streamlit UI — 3-class detection + explainability."""
import json
import math
import os
import re
import sys

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as TF
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from utils.explainer import (
    generate_reasoning,
    highlight_html,
    lime_word_scores,
    linguistic_red_flags,
)
from utils.linguistic_features import (
    FEATURE_NAMES, LinguisticFeatureExtractor, extract_features,
)
from utils.multiclass_classifier import (
    CLASS_COLORS, CLASS_DESC, CLASS_ICONS, CLASS_NAMES, load_model as load_3class,
)
from utils.retrieval_classifier import RetrievalFactChecker

MODELS_DIR  = os.path.join(ROOT, "models")
_LING_EXT = LinguisticFeatureExtractor()

# ── model loaders (cached) ───────────────────────────────────────────────────

@st.cache_resource
def _device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


@st.cache_resource
def load_binary_ensemble():
    return joblib.load(os.path.join(MODELS_DIR, "stage4_ensemble.joblib"))


@st.cache_resource
def load_binary_roberta():
    d = os.path.join(MODELS_DIR, "stage3_llm")
    tok = AutoTokenizer.from_pretrained(d)
    dev = _device()
    mdl = AutoModelForSequenceClassification.from_pretrained(d).to(dev).eval()
    return tok, mdl


@st.cache_resource
def load_3class_roberta():
    """Returns (tok, model) for the best available 3-class RoBERTa.

    Priority:
      1. models/stage3_general/  — trained on FEVER (all domains) + LIAR (political)
      2. models/stage3c_liar_roberta/ — trained on LIAR only (political claims)
      3. (None, None)            — fall back to logistic regression
    """
    for subdir in ("stage3_general", "stage3c_liar_roberta"):
        d = os.path.join(MODELS_DIR, subdir)
        # Verify the directory actually contains a saved model (config.json is always present)
        if os.path.isfile(os.path.join(d, "config.json")):
            tok = AutoTokenizer.from_pretrained(d)
            dev = _device()
            mdl = AutoModelForSequenceClassification.from_pretrained(d).to(dev).eval()
            return tok, mdl
    return None, None


@st.cache_resource
def load_3class_lr():
    return load_3class()


@st.cache_resource(show_spinner="Loading retrieval fact-checker (first run only)…")
def load_fact_checker() -> RetrievalFactChecker:
    """Retrieval + NLI pipeline (DuckDuckGo live web search + DeBERTa-v3-MNLI-FEVER-ANLI).
    Loads once per session; subsequent claims only pay DDG + NLI time."""
    return RetrievalFactChecker()


# Cache the *full* fact-check result by (claim, top_k). Previously every
# click re-fired DDG + NLI on a fresh, non-deterministic snippet pool, so
# back-to-back runs of the same claim returned different verdicts and
# different "strongest evidence" cards. With this cache, a given claim
# returns a stable answer for an hour — the user can re-open the panel,
# scroll the breakdown, etc., without the headline shifting under them.
# `ttl=3600` lets fact-check sites re-publish corrections within an hour.
@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def _cached_fact_check(claim: str, top_k_pages: int) -> dict:
    fc = load_fact_checker()
    return fc.classify(claim, top_k_pages=top_k_pages)


@st.cache_resource(show_spinner="Loading evidence summarizer (first run only)…")
def load_evidence_summarizer():
    """BART-large-CNN — abstractive multi-source summariser. Used for the
    evidence-synthesis half of the AI overview. Encoder-decoder, ~5–8 s on
    MPS for ~1k-char input."""
    from transformers import pipeline as hf_pipeline
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return hf_pipeline("summarization", model="facebook/bart-large-cnn", device=dev)


def _t5_reframe_disinfo(claim: str) -> str:
    """Ask flan-T5 for a one-sentence factual correction of a false claim.

    Empirically this `factual correction` framing beats every "negate" or
    "add not" prompt — flan-T5 reliably produces the form
        "Sugar consumption under daily recommended limit is not bad for health."
    instead of botching the negation (e.g. flipping "under" → "over").

    Returns "" on failure so the caller can fall back to a generic opener.
    """
    try:
        gen = _load_xai_generator()  # flan-T5-large
        prompt = (
            "The following claim is incorrect. State the factual correction "
            f'in one short sentence:\n"{claim}"\n\nCorrection:'
        )
        out = gen(prompt, max_new_tokens=70, do_sample=False, num_beams=4)
        text = out[0]["generated_text"].strip()
        # Strip stray quotes / leading punctuation flan-T5 sometimes emits
        text = text.strip('"').strip("'").strip()
        text = re.sub(r"^[\"'\.,;:]+", "", text).strip()
        return text.rstrip(".")
    except Exception:
        return ""


def generate_evidence_summary(claim: str, verdict: str,
                              evidence: list, max_sources: int = 4) -> str:
    """Generate a Google-AI-Overview-style answer with two parts:

        Part 1 (opener):    "Yes/No/Not enough evidence, [reframed claim]."
        Part 2 (synthesis): 2-3 sentence summary of the retrieved sources.

    Why a hybrid of two models?
        flan-T5-large follows imperative format directives ("write the
            factual correction") but is poor at multi-source synthesis —
            it copies evidence verbatim instead of paraphrasing.
        BART-large-CNN writes fluent multi-source synthesis but ignores
            format instructions — left to its own devices it produces a
            neutral summary that never directly answers the claim.
        Using each for its strength gives us both a directive opener
        AND a rich evidence synthesis.

    Pipeline:
      1. Re-rank evidence by NLI directional confidence (max of entail/contra).
      2. Build the opener:
            Real           → "Yes, {claim}."        (no rewriting needed)
            Disinformation → "No, {flan-T5 factual correction}."
            Misinformation → "Not enough evidence to confirm or refute…"
      3. Build the synthesis with BART over the top-k snippets. Input is
         framed as "Here is what the retrieved sources report. According to
         {src}: {text} …" — no claim text in the prompt, so BART can't echo it.
      4. Concatenate "{opener} {synthesis}". On any model failure we still
         return a usable opener so the UI never goes blank.
    """
    if not evidence:
        return ""

    # 1. Re-rank by NLI directional confidence — strongest entail/contra first.
    #    Then enforce a quality floor so BART only ever sees snippets that
    #    are *actually about the claim*. The previous version handed BART
    #    whatever ranked in the top-k by NLI score, which let off-topic or
    #    foreign-language snippets (e.g. a Polish "Google Earth has desktop,
    #    web, mobile versions" page) leak into the AI Overview text.
    #
    #    A snippet must clear:
    #       word_ov  ≥ 0.20  → at least 20% of claim content-words appear
    #                          in the snippet body
    #       title_ov ≥ 0.10  → the source's *title* shares some content
    #                          word with the claim (kills generic landing
    #                          pages where the body happens to mention
    #                          a claim keyword once)
    #
    #    Use a stable secondary sort (URL, then snippet prefix) so ties
    #    in `_rel` always break the same way — same evidence pool now
    #    produces an identical BART input string across runs.
    def _rel(e):
        return max(e.get("entail", 0.0), e.get("contra", 0.0))
    def _sort_key(e):
        return (-_rel(e),
                e.get("url", ""),
                (e.get("sentence", "") or "")[:60])

    eligible = [
        e for e in evidence
        if e.get("word_ov", 0.0) >= 0.20 and e.get("title_ov", 0.0) >= 0.10
    ]
    # Fallback: if too strict (most claims would naturally have at least 1
    # eligible snippet, but keep a graceful path), relax to word_ov ≥ 0.10.
    if len(eligible) < 2:
        eligible = [
            e for e in evidence
            if e.get("word_ov", 0.0) >= 0.10
        ]

    # Verdict-aligned filter — BART only summarises snippets that vote
    # *for* the verdict the headline shows. Without this, a Disinformation
    # verdict could be followed by a BART summary built from a Scientific
    # American article on Earth-being-a-spheroid (entail=0.30, contra=0.30)
    # whose first sentence reads as soft-supporting the flat-earth claim.
    # The user then sees a definitive "Disinformation" badge over a
    # hedged-sounding evidence overview that quotes the source's
    # tangential framing instead of refuting the claim.
    #
    # The cuts:
    #   Disinformation → keep only snippets with contra ≥ 0.50
    #                    (BART quotes the refutations, not the spheroid
    #                    article)
    #   Real           → keep only snippets with entail ≥ 0.50
    #   Misinformation → no directional cut (the verdict itself is
    #                    "evidence is mixed", so summarising mixed
    #                    evidence is correct behaviour)
    #
    # Fallback: if the directional cut leaves <2 snippets, drop the cut
    # and use the existing `eligible` set — a slightly off-message
    # summary beats no summary on a sparse-evidence claim.
    if verdict == "Disinformation":
        directional = [e for e in eligible if e.get("contra", 0.0) >= 0.50]
    elif verdict == "Real":
        directional = [e for e in eligible if e.get("entail", 0.0) >= 0.50]
    else:
        directional = eligible
    if len(directional) >= 2:
        eligible = directional

    top = sorted(eligible, key=_sort_key)[:max_sources]

    # 2. Build the directive opener
    if verdict == "Real":
        opener = f"Yes, {claim.rstrip('. ').strip()}."
    elif verdict == "Disinformation":
        rewritten = _t5_reframe_disinfo(claim)
        if rewritten:
            # lower-case first letter so it flows after the comma
            rewritten = rewritten[0].lower() + rewritten[1:]
            opener = f"No, {rewritten}."
        else:
            opener = "No, this claim is contradicted by the retrieved evidence."
    else:  # Misinformation / unclear
        opener = ("Not enough evidence to confirm or refute this claim "
                  "from the retrieved sources.")

    # 3. Build the BART synthesis (no claim text → no echo).
    #    Quality-floor: if fewer than 2 eligible snippets survived the
    #    relevance filter, skip the synthesis altogether. A confident-
    #    sounding 2-sentence summary built on 1 weak snippet is worse
    #    than just the directive opener — better to be honest about
    #    sparse evidence than to fluently hallucinate.
    chunks = []
    if len(top) >= 2:
        for e in top:
            src  = re.sub(r"\s+", " ", e.get("source", "Source")).strip()[:60]
            text = re.sub(r"\s+", " ", e.get("sentence", "")).strip()[:300]
            if text:
                chunks.append(f"According to {src}: {text}")

    synthesis = ""
    if chunks:
        article = "Here is what the retrieved sources report. " + " ".join(chunks)
        try:
            bart = load_evidence_summarizer()
            out = bart(
                article,
                max_length=130,
                min_length=55,
                do_sample=False,
                num_beams=5,
                length_penalty=1.2,
                no_repeat_ngram_size=3,
                truncation=True,
            )
            synthesis = out[0]["summary_text"].strip()
            # Strip any echoed framing
            for echo in (
                "Here is what the retrieved sources report.",
                "Here is what the retrieved sources report",
                "the retrieved sources report:",
                "the retrieved sources say:",
            ):
                synthesis = synthesis.replace(echo, "").strip()
            synthesis = re.sub(r"\s{2,}", " ", synthesis).strip()
        except Exception:
            synthesis = ""

    # 4. Combine
    return f"{opener} {synthesis}" if synthesis else opener


# ── inference helpers ────────────────────────────────────────────────────────

def _roberta_probs(text, tok, mdl, max_len=256):
    dev = _device()
    enc = tok([text], truncation=True, padding="max_length",
              max_length=max_len, return_tensors="pt").to(dev)
    with torch.no_grad():
        logits = mdl(**enc).logits
    return TF.softmax(logits, dim=-1).cpu().numpy()[0]


def classify(text: str) -> dict:
    bundle  = load_binary_ensemble()
    tok_b, mdl_b = load_binary_roberta()
    lr_3c   = load_3class_lr()
    tok_3c, mdl_3c = load_3class_roberta()

    # ── binary: fake vs real ──────────────────────────────────────────────
    tf_pr   = bundle["tfidf"].predict_proba([text])[0]       # [P(fake), P(real)]
    ling_pr = bundle["linguistic"].predict_proba([text])[0]
    rob_pr  = _roberta_probs(text, tok_b, mdl_b, max_len=256)  # [P(fake), P(real)]
    meta_in = np.hstack([tf_pr, ling_pr, rob_pr]).reshape(1, -1)
    ensemble_pr = bundle["meta"].predict_proba(meta_in)[0]
    p_fake  = float(ensemble_pr[0])
    p_real  = float(ensemble_pr[1])

    # ── 3-class: Disinfo / Misinfo / Real ────────────────────────────────
    if tok_3c is not None:
        # prefer fine-tuned RoBERTa
        p3 = _roberta_probs(text, tok_3c, mdl_3c, max_len=128)
    else:
        # fallback to logistic regression
        p3 = lr_3c.predict_proba([text])[0]

    # blend: if binary says real strongly, upweight class=2 in 3-class
    if p_real > 0.65:
        p3 = p3 * 0.5 + np.array([0, 0, 1.0]) * 0.5
    elif p_fake > 0.65:
        p3 = p3 * 0.5 + np.array([0.5, 0.5, 0.0]) * 0.5
    p3 = p3 / p3.sum()

    final_class = int(np.argmax(p3))
    confidence  = float(p3[final_class])

    # ── linguistic features ───────────────────────────────────────────────
    ling_vals = extract_features(text)
    ling_dict = dict(zip(FEATURE_NAMES, ling_vals))
    flags     = linguistic_red_flags(ling_dict)

    return {
        "class_idx":    final_class,
        "class_name":   CLASS_NAMES[final_class],
        "class_color":  CLASS_COLORS[final_class],
        "class_icon":   CLASS_ICONS[final_class],
        "class_desc":   CLASS_DESC[final_class],
        "confidence":   confidence,
        "p3":           p3.tolist(),
        "p_fake":       p_fake,
        "p_real":       p_real,
        "per_stage": {
            "TF-IDF baseline": {"fake": round(float(tf_pr[0]),3), "real": round(float(tf_pr[1]),3)},
            "Linguistic":      {"fake": round(float(ling_pr[0]),3), "real": round(float(ling_pr[1]),3)},
            "RoBERTa":         {"fake": round(float(rob_pr[0]),3), "real": round(float(rob_pr[1]),3)},
            "Ensemble":        {"fake": round(p_fake,3), "real": round(p_real,3)},
        },
        "ling_vals":  ling_vals,
        "ling_dict":  ling_dict,
        "ling_flags": flags,
    }


def get_lime_html(text, bundle):
    """Run LIME on the TF-IDF pipeline (fast, no GPU)."""
    tfidf_pipe = bundle["tfidf"]
    scores = lime_word_scores(text, tfidf_pipe.predict_proba, label=0, num_features=15, num_samples=300)
    return highlight_html(text, scores), scores


# ── UI helpers ───────────────────────────────────────────────────────────────

def _badge(label, color, icon):
    return (
        f'<div style="display:inline-block;background:{color};color:#fff;'
        f'padding:8px 20px;border-radius:8px;font-size:1.3rem;font-weight:700;'
        f'letter-spacing:0.5px">{icon} {label}</div>'
    )


def _conf_bar(value, color):
    pct = int(value * 100)
    return (
        f'<div style="background:#eee;border-radius:6px;height:16px;width:100%">'
        f'<div style="width:{pct}%;background:{color};height:16px;border-radius:6px;'
        f'transition:width 0.4s"></div></div>'
        f'<small style="color:#555">{pct}% confidence</small>'
    )


def _render_3class_bars(p3):
    for i, (name, color, icon) in enumerate(zip(CLASS_NAMES, CLASS_COLORS, CLASS_ICONS)):
        pct = int(p3[i] * 100)
        st.markdown(
            f'<div style="margin:4px 0">'
            f'<span style="font-weight:600;width:160px;display:inline-block">{icon} {name}</span>'
            f'<div style="display:inline-block;width:200px;background:#eee;border-radius:4px;height:14px;vertical-align:middle">'
            f'<div style="width:{pct}%;background:{color};height:14px;border-radius:4px"></div></div>'
            f'&nbsp;<span style="font-size:0.85rem">{pct}%</span></div>',
            unsafe_allow_html=True,
        )



# ── XAI helpers ──────────────────────────────────────────────────────────────

def score_sentences(text: str, tfidf_pipe) -> list:
    """Split text into sentences and rank each by P(fake) using TF-IDF model."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if len(s.split()) >= 5]
    if not sentences:
        return []
    probs = tfidf_pipe.predict_proba(sentences)[:, 0]
    return sorted(zip(sentences, probs.tolist()), key=lambda x: -x[1])


# Common words that should never be shown as "suspicious" to users
_STOP_WORDS = {
    "the","a","an","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","need","dare","ought","used","it","its","this","that",
    "these","those","i","we","you","he","she","they","what","which","who",
    "how","all","each","every","both","few","more","most","other","some",
    "such","no","not","only","same","so","than","too","very","just","but",
    "and","or","as","at","by","for","from","in","of","on","to","with",
}

def _meaningful_words(word_scores, threshold=0.07, min_len=4):
    """Filter out stop words, short words, and weak scores from LIME results."""
    return [
        w for w, s in (word_scores or [])
        if abs(s) >= threshold
        and len(w) >= min_len
        and w.lower() not in _STOP_WORDS
        and w.isalpha()
    ]


def _plain_xai_summary(res: dict, word_scores) -> str:
    """Return a short, plain-English 'why flagged' paragraph — zero jargon."""
    ld          = res["ling_dict"]
    per_stage   = res["per_stage"]
    class_name  = res["class_name"]
    class_idx   = res["class_idx"]
    confidence  = res["confidence"]
    p_fake      = res["p_fake"]
    is_fake     = class_idx in (0, 1)

    # Use meaningful words only — no stop words, no single-letter tokens
    fake_words = _meaningful_words(
        [(w, s) for w, s in (word_scores or []) if s > 0], threshold=0.07
    )[:3]
    real_words = _meaningful_words(
        [(w, -s) for w, s in (word_scores or []) if s < 0], threshold=0.07
    )[:3]

    stage_votes = {k: "fake" if v["fake"] > 0.5 else "real" for k, v in per_stage.items()}
    n_fake      = sum(1 for v in stage_votes.values() if v == "fake")

    # Use p_fake (binary) for agreement framing — 3-class confidence can be low
    # even when the binary signal is strong (e.g. dis 37% vs mis 41% = uncertain
    # which fake sub-type, but overall fake signal is strong)
    binary_strong = p_fake >= 0.70

    sentences = []

    # ── Opening verdict — no "this this" ────────────────────────────────
    if confidence >= 0.80:
        sentences.append(f"Our system is **confident** this content is **{class_name}**.")
    elif confidence >= 0.60:
        sentences.append(f"Our system flags this content as likely **{class_name}**.")
    else:
        # Low 3-class confidence but may still have a strong binary fake signal
        if binary_strong and is_fake:
            sentences.append(
                f"Our system is uncertain whether this is Misinformation or "
                f"Disinformation, but is confident the content is **not credible**."
            )
        elif is_fake:
            sentences.append(
                f"Our system leans toward **{class_name}**, but the result is uncertain. "
                f"Treat this with caution and verify independently."
            )
        else:
            sentences.append(
                f"Our system leans toward **credible**, but is not fully certain. "
                f"The signals are mixed."
            )

    # ── Agreement across checks — only assert "every" if binary is also strong ──
    if n_fake == 4 and binary_strong and is_fake:
        sentences.append(
            "Every independent check raised a red flag — word patterns, "
            "writing style, and AI analysis all point the same direction."
        )
    elif n_fake == 4 and is_fake and not binary_strong:
        sentences.append(
            "Most of our checks lean toward false content, though the signals are not strong enough to be definitive."
        )
    elif n_fake == 0 and not is_fake:
        sentences.append(
            "Every check came back clean — no warning signs in the "
            "writing style, word choices, or overall language."
        )
    elif n_fake >= 3 and is_fake:
        sentences.append(
            f"{n_fake} out of 4 checks flagged this as suspicious."
        )
    elif n_fake <= 1 and is_fake:
        sentences.append(
            "The signals are mostly inconclusive — only one check raised a concern."
        )

    # ── Writing style ────────────────────────────────────────────────────
    style_flags = []
    if ld.get("exclaim_count", 0) >= 2:
        style_flags.append(f"heavy use of exclamation marks ({int(ld['exclaim_count'])})")
    if ld.get("upper_ratio", 0) > 0.06:
        style_flags.append("words written in ALL CAPS")
    if ld.get("vader_compound", 0) < -0.3:
        style_flags.append("language designed to trigger fear or anger")
    if ld.get("lexical_diversity", 0) > 0.85:
        style_flags.append("unusually varied vocabulary")

    if style_flags and is_fake:
        sentences.append(
            "The writing has telltale signs of misleading content: "
            + ", ".join(style_flags) + "."
        )
    elif not style_flags and not is_fake:
        sentences.append(
            "The tone is calm and factual, with no emotional manipulation or unusual formatting."
        )

    # ── Word-level signals (only meaningful words) ───────────────────────
    if fake_words and is_fake:
        joined = '", "'.join(fake_words)
        sentences.append(
            f'Words like "{joined}" are commonly found in misleading '
            f"content and contributed to this verdict."
        )
    elif real_words and not is_fake:
        joined = '", "'.join(real_words)
        sentences.append(
            f'Words like "{joined}" are typical of factual reporting '
            f"and supported the credibility verdict."
        )

    return "  \n".join(sentences)


def _render_warning_signs(res: dict, word_scores) -> str:
    """Render 3–4 plain-English warning sign (or green-flag) chips.
    Designed for everyday users — no scores, no model names, no jargon.
    """
    ld        = res["ling_dict"]
    per_stage = res["per_stage"]
    is_fake   = res["class_idx"] in (0, 1)
    class_color = res["class_color"]
    fake_words  = _meaningful_words([(w,s) for w,s in (word_scores or []) if s>0])[:3]
    real_words  = _meaningful_words([(w,-s) for w,s in (word_scores or []) if s<0])[:3]
    stage_votes = {k: "fake" if v["fake"] > 0.5 else "real" for k, v in per_stage.items()}
    n_fake      = sum(1 for v in stage_votes.values() if v == "fake")
    rob         = per_stage.get("RoBERTa", {})
    rob_conf    = int(max(rob.get("fake", 0), rob.get("real", 0)) * 100)
    rob_is_fake = rob.get("fake", 0) > 0.5

    RED   = "#e74c3c"
    GREEN = "#27ae60"
    GRAY  = "#555566"

    signs = []  # list of (icon, title, body, color)

    # ── 1. AI confidence ─────────────────────────────────────────────────
    if rob_conf >= 80:
        level = "Very confident"
    elif rob_conf >= 60:
        level = "Fairly confident"
    else:
        level = "Uncertain"

    if rob_is_fake:
        signs.append(("🤖", "AI read the full text",
            f"{level} this is fake — the language patterns closely match misleading content it was trained to detect.",
            RED if rob_conf >= 70 else GRAY))
    else:
        signs.append(("🤖", "AI read the full text",
            f"{level} this is real — the language patterns match credible, factual reporting.",
            GREEN if rob_conf >= 70 else GRAY))

    # ── 2. Consistency across checks ─────────────────────────────────────
    if n_fake == 4:
        signs.append(("🔍", "All checks agree",
            "Every method we used — word patterns, writing style, and AI analysis — flagged this independently.",
            RED))
    elif n_fake == 0:
        signs.append(("🔍", "All checks agree",
            "Every method we used came back clean. No red flags from any angle.",
            GREEN))
    elif n_fake >= 3:
        signs.append(("🔍", "Most checks raised a flag",
            f"{n_fake} out of 4 methods flagged this. One method disagreed, adding a small degree of uncertainty.",
            RED))
    else:
        signs.append(("🔍", "Checks are mixed",
            f"Only {n_fake} of 4 methods flagged this. The signals are not strongly consistent — treat with caution.",
            GRAY))

    # ── 3. Writing style ─────────────────────────────────────────────────
    style_issues = []
    if ld.get("exclaim_count", 0) >= 2:
        style_issues.append(f"{int(ld['exclaim_count'])} exclamation marks")
    if ld.get("upper_ratio", 0) > 0.06:
        style_issues.append("ALL CAPS words")
    if ld.get("vader_compound", 0) < -0.3:
        style_issues.append("fear-based language")
    if ld.get("lexical_diversity", 0) > 0.85:
        style_issues.append("unusually varied vocabulary")

    if style_issues:
        signs.append(("✍️", "Writing style is a red flag",
            f"This text uses {', '.join(style_issues)}. These are common tactics in misleading or emotionally manipulative content.",
            RED))
    elif is_fake:
        signs.append(("✍️", "Writing style looks normal",
            "No obvious red flags in the writing style — the concern comes from the overall language pattern, not punctuation or tone.",
            GRAY))
    else:
        signs.append(("✍️", "Writing style looks credible",
            "The text is written in a calm, neutral tone with no emotional manipulation or unusual formatting.",
            GREEN))

    # ── 4. Specific words (only if LIME ran and found something) ─────────
    if fake_words and is_fake:
        fw_joined = '", "'.join(fake_words)
        signs.append(("🔑", "Suspicious word choices",
            f'Words like "{fw_joined}" appeared and are strongly associated with misleading content.',
            RED))
    elif real_words and not is_fake:
        rw_joined = '", "'.join(real_words)
        signs.append(("🔑", "Word choices support credibility",
            f'Words like "{rw_joined}" are typically found in verified, factual reporting.',
            GREEN))

    # ── render ────────────────────────────────────────────────────────────
    html = '<div style="display:flex;flex-direction:column;gap:10px;margin-top:6px">'
    for icon, title, body, color in signs:
        dot_color = color
        html += (
            f'<div style="display:flex;gap:14px;align-items:flex-start;'
            f'background:#1a1a2e;border-radius:10px;padding:14px 16px">'
            f'<div style="font-size:1.4rem;line-height:1;padding-top:2px">{icon}</div>'
            f'<div style="flex:1">'
            f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:5px">'
            f'<span style="font-weight:700;color:#eeeeee;font-size:0.92rem">{title}</span>'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{dot_color};'
            f'display:inline-block;flex-shrink:0"></span>'
            f'</div>'
            f'<span style="color:#bbbbcc;font-size:0.85rem;line-height:1.6">{body}</span>'
            f'</div></div>'
        )
    html += '</div>'
    return html


def _feature_comparison_text(ling_dict: dict) -> str:
    """Plain-text comparison of this text's features vs fake/real norms."""
    from utils.explainer import _FAKE_MEANS, _REAL_MEANS
    rows = []
    features = [
        ("exclaim_count", "Exclamation marks", "{:.0f}"),
        ("upper_ratio",   "ALL-CAPS ratio",    "{:.1%}"),
        ("vader_compound","Sentiment (VADER)",  "{:+.2f}"),
        ("gunning_fog",   "Fog index",          "{:.1f}"),
        ("lexical_diversity", "Lexical diversity", "{:.2f}"),
    ]
    for key, label, fmt in features:
        val  = ling_dict.get(key, 0.0)
        fake = _FAKE_MEANS.get(key, 0.0)
        real = _REAL_MEANS.get(key, 0.0)
        dist_fake = abs(val - fake)
        dist_real = abs(val - real)
        closer = "real" if dist_real <= dist_fake else "fake"
        arrow  = "✅" if closer == "real" else "🔴"
        rows.append(
            f'<tr>'
            f'<td style="padding:4px 10px;color:#cccccc">{label}</td>'
            f'<td style="padding:4px 10px;color:#eeeeee;font-weight:600">{fmt.format(val)}</td>'
            f'<td style="padding:4px 10px;color:#27ae60">{fmt.format(real)}</td>'
            f'<td style="padding:4px 10px;color:#e74c3c">{fmt.format(fake)}</td>'
            f'<td style="padding:4px 10px">{arrow} closer to {closer}</td>'
            f'</tr>'
        )
    return (
        '<table style="width:100%;border-collapse:collapse;font-size:0.85rem">'
        '<thead><tr>'
        '<th style="padding:4px 10px;color:#888;text-align:left">Feature</th>'
        '<th style="padding:4px 10px;color:#f39c12;text-align:left">This text</th>'
        '<th style="padding:4px 10px;color:#27ae60;text-align:left">Real avg</th>'
        '<th style="padding:4px 10px;color:#e74c3c;text-align:left">Fake avg</th>'
        '<th style="padding:4px 10px;color:#888;text-align:left">Verdict</th>'
        '</tr></thead><tbody>'
        + "".join(rows)
        + '</tbody></table>'
    )


# ── flan-T5 XAI generator (local, no API key) ────────────────────────────────

# ── flan-T5-large XAI generator (local, no API key) ──────────────────────────

@st.cache_resource(show_spinner="Loading XAI model (first run only)…")
def _load_xai_generator():
    """Load flan-T5-large for local fact-check generation via transformers."""
    from transformers import pipeline as hf_pipeline
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return hf_pipeline(
        "text2text-generation",
        model="google/flan-t5-large",
        device=dev,
    )


def llm_summarize(input_text: str, res: dict, word_scores):
    """Generate a two-part XAI explanation.

    - 'classification': why the model flagged it  (from generate_reasoning — rich, data-driven)
    - 'factcheck':      is the claim true/false    (from flan-T5-large — world knowledge)

    Returns dict {"classification": str, "factcheck": str} or None on failure.
    """
    try:
        generator = _load_xai_generator()
    except Exception:
        return None

    # ── Part 1: why flagged — plain-English summary (no jargon) ─────────
    why_text = _plain_xai_summary(res, word_scores)
    why_text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", why_text)
    why_text = why_text.replace("  \n", "<br>")

    # ── Part 2: fact check — flan-T5-large ───────────────────────────────
    fact_prompt = (
        f"Fact check this claim. State if it is true or false and explain "
        f"why in 2 clear sentences: \"{input_text[:300]}\""
    )
    try:
        fact_text = generator(
            fact_prompt,
            max_new_tokens=120,
            do_sample=False,
            num_beams=4,
        )[0]["generated_text"].strip()
        # flan-T5 sometimes adds spaces before punctuation — clean up
        fact_text = re.sub(r"\s+([,\.;:!?])", r"\1", fact_text)
    except Exception:
        fact_text = ""

    return {"classification": why_text, "factcheck": fact_text}


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Misinformation Detector",
        page_icon="🔍",
        layout="wide",
    )
    st.markdown(
        "<h1 style='margin-bottom:0'>🔍 Misinformation & Disinformation Detector</h1>"
        "<p style='color:#666;margin-top:4px'>Capstone INSD 5940 · Asutosh Paluri · UNT</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    tabs = st.tabs(["Classify & Explain", "Fact-Check with Evidence"])

    # ── TAB 1: classify + explain ─────────────────────────────────────────
    with tabs[0]:
        col_in, col_out = st.columns([1, 1], gap="large")

        with col_in:
            st.subheader("Enter text to analyse")
            examples = {
                "Custom…": "",
                "Conspiracy claim": "BREAKING: 5G towers are secretly injecting nanobots into people during COVID vaccinations. The government KNOWS and is covering it up!!!",
                "Misleading stat": "Studies show immigrants commit 40% more crimes, experts say the data proves open borders are dangerous for American families.",
                "Real news snippet": "The Federal Reserve raised interest rates by 25 basis points on Wednesday, the tenth increase since March 2022, citing persistent inflation concerns.",
                "Satire (ambiguous)": "Scientists discover that eating pizza three times a week extends life expectancy by 12 years, according to a study funded by Big Pizza.",
                "Short factual claim": "The Earth is round.",
            }
            choice = st.selectbox("Load an example", list(examples.keys()))
            text = st.text_area(
                "Text / statement / social-media post",
                value=examples[choice],
                height=160,
                placeholder="Paste a news headline, tweet, or article excerpt…",
            )
            run_btn    = st.button("Analyse ▶", type="primary", disabled=not text.strip())
            lime_check = st.checkbox("Include word-level highlight (LIME — adds ~10 s)", value=True)
            st.caption(
                "Live reasoning — every sentence is generated from the text you submit."
            )

        # Hybrid pipeline runs once per click; results are reused below.
        analyzed     = bool(run_btn and text.strip())
        res          = None
        word_scores  = []
        html_text    = ""
        llm_result   = None

        if analyzed:
            with st.spinner("Running models…"):
                res = classify(text)
            if lime_check:
                with st.spinner("Running LIME word analysis (used in reasoning)…"):
                    bundle = load_binary_ensemble()
                    html_text, word_scores = get_lime_html(text, bundle)
            with st.spinner("Generating AI explanation…"):
                llm_result = llm_summarize(text, res, word_scores if lime_check else None)

        with col_out:
            if not analyzed:
                st.markdown(
                    '<div style="padding:40px;text-align:center;color:#999;background:#f8f9fa;'
                    'border-radius:8px">Enter text and click <b>Analyse ▶</b></div>',
                    unsafe_allow_html=True,
                )
            else:
                # ── verdict badge ─────────────────────────────────────────
                st.markdown(_badge(res["class_name"], res["class_color"], res["class_icon"]),
                            unsafe_allow_html=True)
                st.markdown(_conf_bar(res["confidence"], res["class_color"]),
                            unsafe_allow_html=True)
                st.markdown("")

                # ── 3-class probability bars ──────────────────────────────
                st.markdown("**Classification breakdown**")
                _render_3class_bars(res["p3"])
                st.markdown("")

                # ── XAI box: why flagged + fact check ─────────────────────
                classification_body = llm_result["classification"] if llm_result else ""
                factcheck_body      = llm_result.get("factcheck", "") if llm_result else ""
                if not classification_body:
                    plain = _plain_xai_summary(res, word_scores if lime_check else None)
                    classification_body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", plain).replace("  \n", "<br>")

                factcheck_html = (
                    f'<div style="margin-top:14px;padding-top:12px;'
                    f'border-top:1px solid rgba(255,255,255,0.1)">'
                    f'<span style="font-size:0.75rem;font-weight:800;color:#aaaacc;'
                    f'letter-spacing:1px;text-transform:uppercase">What the facts say</span>'
                    f'<br><span style="font-size:0.9rem;line-height:1.65;color:#dddddd">'
                    f'{factcheck_body}</span></div>'
                ) if factcheck_body else ""

                st.markdown(
                    f'<div style="border-left:5px solid {res["class_color"]};'
                    f'border-radius:8px;padding:16px 20px;margin-bottom:14px">'
                    f'<span style="font-size:0.75rem;font-weight:800;color:{res["class_color"]};'
                    f'letter-spacing:1px;text-transform:uppercase">Why this was flagged</span>'
                    f'<br><br><span style="font-size:0.93rem;line-height:1.7;color:#dddddd">'
                    f'{classification_body}</span>'
                    f'{factcheck_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # ── warning signs ─────────────────────────────────────────
                st.markdown("**What we found**")
                st.markdown(
                    _render_warning_signs(res, word_scores if lime_check else None),
                    unsafe_allow_html=True,
                )
                st.markdown("")

                # ── sentence breakdown (expander — optional detail) ───────
                with st.expander("🔎 Which sentences are most suspicious?"):
                    scored = score_sentences(text, load_binary_ensemble()["tfidf"])
                    if not scored:
                        st.info("Text is too short to break down sentence by sentence.")
                    else:
                        for sent, p in scored[:5]:
                            if p > 0.7:
                                label, bar_color = "⚠️ Likely problematic", "#e74c3c"
                            elif p > 0.45:
                                label, bar_color = "🔶 Worth checking", "#e67e22"
                            else:
                                label, bar_color = "✅ Looks fine", "#27ae60"
                            st.markdown(
                                f'<div style="border-left:4px solid {bar_color};'
                                f'padding:10px 14px;margin:6px 0;background:#1a1a2e;border-radius:6px">'
                                f'<span style="font-size:0.75rem;color:{bar_color};font-weight:700">'
                                f'{label}</span><br>'
                                f'<span style="font-size:0.88rem;color:#dddddd;line-height:1.5">{sent}</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                # ── LIME word highlight ───────────────────────────────────
                if lime_check and html_text:
                    st.markdown("---")
                    st.markdown("**🔤 Word-level influence  (🔴 pushes toward Fake · 🟢 pushes toward Real)**")
                    st.markdown(
                        f'<div style="line-height:2;font-size:1.05rem;'
                        f'padding:12px;background:#f8f9fa;border-radius:8px">{html_text}</div>',
                        unsafe_allow_html=True,
                    )

    # ── TAB 2: retrieval fact-check (live web search + NLI) ───────────────
    with tabs[1]:
        st.subheader("Fact-check a specific claim")
        st.caption(
            "Pulls in live web evidence and returns a verdict with sources."
        )

        example_claims = {
            "Custom…": "",
            "Everyday fact (Real)":            "Water boils at 100 degrees Celsius at sea level",
            "Health claim (Real)":             "Smoking increases the risk of lung cancer",
            "Scientific consensus (Real)":     "Climate change is caused by human activities",
            "Known conspiracy (Disinfo)":      "Vaccines cause autism",
            "5G conspiracy (Disinfo)":         "5G networks cause COVID-19",
            "Flat-earth (Disinfo)":            "The Earth is flat",
            "Brain myth (Disinfo)":            "Humans only use 10% of their brains",
            "Ambiguous (Misinfo)":             "Having sugar consumption daily is bad for health",
        }
        col_claim, col_result = st.columns([1, 1], gap="large")

        with col_claim:
            pick = st.selectbox("Load a sample claim", list(example_claims.keys()),
                                key="fc_pick")
            claim_text = st.text_area(
                "Claim / statement to fact-check",
                value=example_claims[pick],
                height=130,
                placeholder="e.g. 'The Great Wall of China is visible from space'",
                key="fc_claim",
            )
            top_k_pages = st.slider("Web results per query",            3, 8, 5,
                                    key="fc_topk",
                                    help="Each query returns up to this many snippets. "
                                         "The pipeline fires two queries (raw claim + "
                                         "fact-check backup) and dedupes across both.")
            fc_run = st.button("Fact-check ▶", type="primary",
                               disabled=not claim_text.strip(), key="fc_run")
            st.caption(
                "First run loads the NLI model (~5 s on MPS). Each claim after that takes "
                "~5-10 s (DuckDuckGo live search + NLI inference on ~10 snippets)."
            )

        with col_result:
            if fc_run and claim_text.strip():
                with st.spinner("Retrieving web evidence + running NLI…"):
                    # Cached by (claim, top_k_pages) — same claim returns the
                    # same answer for an hour, so the headline + breakdown +
                    # AI overview stop drifting between clicks.
                    fc_res = _cached_fact_check(
                        claim_text.strip(),
                        top_k_pages,
                    )

                # ── verdict badge ────────────────────────────────────────
                cls_name = fc_res["label"]
                cls_idx  = CLASS_NAMES.index(cls_name) if cls_name in CLASS_NAMES else 1
                color    = CLASS_COLORS[cls_idx]
                icon     = CLASS_ICONS[cls_idx]
                st.markdown(_badge(cls_name, color, icon), unsafe_allow_html=True)
                st.markdown(_conf_bar(fc_res["confidence"], color), unsafe_allow_html=True)
                st.markdown("")

                # ── Weak-signal callout ──────────────────────────────────
                # After the new max+mean blend in RetrievalFactChecker, the
                # confidence value genuinely spans 33–99% instead of always
                # railing at 99%. A 50% Disinfo verdict gets the same red
                # badge as a 95% Disinfo verdict, which over-represents
                # certainty. Two trip conditions:
                #   • absolute confidence < 55%  → no class clearly dominates
                #   • spread to runner-up < 15pp → genuinely close call
                # Either fires the banner. Misinformation is the "no clear
                # signal" class by design, so we always show the banner
                # when it wins (otherwise users misread "evidence is mixed"
                # as a definitive verdict).
                _conf  = fc_res["confidence"]
                _probs = fc_res["probs"]
                _runner_up = max(
                    (v for k, v in _probs.items() if k != cls_name),
                    default=0.0,
                )
                _spread = _conf - _runner_up
                _weak = (_conf < 0.55) or (_spread < 0.15) or (cls_name == "Misinformation")
                if _weak:
                    st.markdown(
                        '<div style="background:#2a1f0a;border:1px solid #5a4416;'
                        'border-radius:6px;padding:10px 14px;margin:8px 0 14px 0;'
                        'font-size:0.82rem;color:#e6c870;line-height:1.5">'
                        '<b>⚠ Weak signal — evidence is mixed.</b> '
                        f'The top class (<b>{cls_name}</b>) leads by only '
                        f'<b>{_spread*100:.0f} percentage points</b> over the '
                        f'runner-up at <b>{_conf*100:.0f}% confidence</b>. '
                        'Treat this verdict as suggestive, not definitive — '
                        'read the evidence below before drawing a conclusion.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                # ── 3-class bars ─────────────────────────────────────────
                p3 = [
                    fc_res["probs"]["Disinformation"],
                    fc_res["probs"]["Misinformation"],
                    fc_res["probs"]["Real"],
                ]
                st.markdown("**Classification breakdown**")
                _render_3class_bars(p3)
                st.markdown("")

                # ── evidence summary (Google-AI-style) ───────────────────
                evi_all = fc_res.get("evidence", [])
                if evi_all:
                    with st.spinner("Summarising the retrieved evidence…"):
                        ev_summary = generate_evidence_summary(
                            claim_text.strip(), cls_name, evi_all,
                        )
                    if ev_summary:
                        n_used = min(4, len(evi_all))
                        st.markdown(
                            f'<div style="border-left:5px solid #7aa2f7;'
                            f'border-radius:8px;padding:14px 18px;margin-bottom:12px;'
                            f'background:#1a1a2e">'
                            f'<span style="font-size:0.72rem;font-weight:800;color:#7aa2f7;'
                            f'letter-spacing:1px;text-transform:uppercase">'
                            f'✨ AI evidence overview</span>'
                            f'<br><br><span style="font-size:0.93rem;line-height:1.7;color:#dddddd">'
                            f'{ev_summary}</span>'
                            f'<br><br><span style="font-size:0.72rem;color:#8888aa;font-style:italic">'
                            f'Direct answer by flan-T5-large + evidence synthesis by BART-large-CNN, '
                            f'from the top {n_used} retrieved sources. '
                            f'Verdict above is from DeBERTa-v3-large NLI on the same evidence.'
                            f'</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                # ── evidence card: best-matching snippet ─────────────────
                best = fc_res.get("best_evidence")
                if best:
                    src_url = best.get("url", "") or "#"
                    st.markdown(
                        f'<div style="border-left:5px solid {color};'
                        f'border-radius:8px;padding:14px 18px;margin-bottom:12px;'
                        f'background:#1a1a2e">'
                        f'<span style="font-size:0.72rem;font-weight:800;color:{color};'
                        f'letter-spacing:1px;text-transform:uppercase">Strongest evidence</span>'
                        f'<br><br><span style="font-size:0.92rem;line-height:1.65;color:#dddddd">'
                        f'"{best["sentence"]}"</span>'
                        f'<br><br>'
                        f'<span style="font-size:0.78rem;color:#aaaacc">Source: '
                        f'<a href="{src_url}" target="_blank" style="color:#7aa2f7">'
                        f'{best["source"]}</a></span><br>'
                        f'<span style="font-size:0.78rem;color:#aaaacc">'
                        f'NLI scores: entail <b>{best["entail"]:.2f}</b> · '
                        f'neutral <b>{best["neutral"]:.2f}</b> · '
                        f'contra <b>{best["contra"]:.2f}</b></span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning(
                        "No web evidence retrieved. DDG may be temporarily rate-limiting, "
                        "or the claim is too vague. Verdict defaulted to Misinformation with low confidence."
                    )

                # ── all evidence (expander) ──────────────────────────────
                all_evi = fc_res.get("evidence", [])
                if all_evi:
                    n_shown = min(10, len(all_evi))
                    with st.expander(f"All retrieved evidence  ({fc_res['n_evidence']} web snippets — showing top {n_shown})"):
                        top_sorted = sorted(all_evi, key=lambda s: s["info_score"],
                                            reverse=True)[:n_shown]
                        rows = []
                        for s in top_sorted:
                            rows.append({
                                "Source":    s["source"],
                                "Entail":    round(s["entail"], 3),
                                "Neutral":   round(s["neutral"], 3),
                                "Contra":    round(s["contra"], 3),
                                "Snippet":   s["sentence"][:180] + ("…" if len(s["sentence"]) > 180 else ""),
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True,
                                     hide_index=True)
                        st.caption(
                            "Entail = evidence supports claim · "
                            "Contra = evidence refutes claim · "
                            "Neutral = evidence is unrelated / inconclusive."
                        )
            else:
                st.markdown(
                    '<div style="padding:40px;text-align:center;color:#999;background:#f8f9fa;'
                    'border-radius:8px">Enter a claim and click <b>Fact-check ▶</b></div>',
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
