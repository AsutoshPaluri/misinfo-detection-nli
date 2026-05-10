"""LIME-based word-importance explainer, linguistic anomaly scorer,
and live reasoning generator.

classify_fn must be a callable (list[str]) -> np.ndarray shape (n, 2)
where column 0 = P(fake), column 1 = P(real).
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from lime.lime_text import LimeTextExplainer

# ── LIME ─────────────────────────────────────────────────────────────────────

_EXPLAINER_BINARY = LimeTextExplainer(
    class_names=["Fake", "Real"], bow=True, random_state=42
)


def lime_word_scores(
    text: str,
    predict_fn: Callable,
    label: int = 0,
    num_features: int = 15,
    num_samples: int = 400,
) -> List[Tuple[str, float]]:
    """Return [(word, score)] for the given label (0=fake, 1=real).
    Positive score → pushes toward that label.
    """
    if len(text.split()) < 3:
        return []
    exp = _EXPLAINER_BINARY.explain_instance(
        text,
        predict_fn,
        num_features=num_features,
        num_samples=num_samples,
        labels=[label],
    )
    return exp.as_list(label=label)


def highlight_html(text: str, word_scores: List[Tuple[str, float]]) -> str:
    """Wrap influential words in <span> tags with red/green backgrounds."""
    if not word_scores:
        return text

    score_map = {w.lower(): s for w, s in word_scores}
    max_abs = max(abs(s) for _, s in word_scores) or 1.0

    tokens = re.split(r"(\s+)", text)
    out = []
    for tok in tokens:
        if tok.strip() == "":
            out.append(tok)
            continue
        key = re.sub(r"[^\w]", "", tok).lower()
        score = score_map.get(key, 0.0)
        if abs(score) < 0.01:
            out.append(tok)
        else:
            intensity = min(int(abs(score) / max_abs * 220), 220)
            if score > 0:          # pushes toward FAKE
                bg = f"rgba(231,76,60,{intensity/255:.2f})"
            else:                  # pushes toward REAL
                bg = f"rgba(39,174,96,{intensity/255:.2f})"
            title = f"Score: {score:+.3f}"
            out.append(
                f'<span style="background:{bg};border-radius:3px;'
                f'padding:1px 3px;font-weight:600" title="{title}">{tok}</span>'
            )
    return "".join(out)


# ── Linguistic anomaly ────────────────────────────────────────────────────────

# Approximate means (fake class) observed on GonzaloA training set.
# Features: char_count, word_count, avg_word_len, sent_count, avg_sent_len,
#           exclaim_count, question_count, upper_ratio, digit_ratio,
#           lexical_diversity, flesch_reading_ease, flesch_kincaid_grade,
#           gunning_fog, vader_pos, vader_neg, vader_neu, vader_compound
_FAKE_MEANS = {
    "exclaim_count":      3.2,
    "upper_ratio":        0.12,
    "vader_neg":          0.10,
    "vader_compound":    -0.18,
    "lexical_diversity":  0.74,
    "gunning_fog":       14.0,
    "avg_sent_len":      22.0,
}
_REAL_MEANS = {
    "exclaim_count":      0.4,
    "upper_ratio":        0.04,
    "vader_neg":          0.05,
    "vader_compound":     0.10,
    "lexical_diversity":  0.68,
    "gunning_fog":       12.0,
    "avg_sent_len":      18.0,
}

FEATURE_DESCRIPTIONS = {
    "exclaim_count":     ("Exclamation marks", "High count = sensationalist style"),
    "upper_ratio":       ("ALL-CAPS ratio", "Elevated = emotional manipulation"),
    "vader_neg":         ("Negative sentiment", "High = fear/anger-inducing tone"),
    "vader_compound":    ("Overall sentiment", "Very negative = alarming framing"),
    "lexical_diversity": ("Vocabulary variety", "Unusually high/low vs norm"),
    "gunning_fog":       ("Readability (Fog)", "Very complex text can obscure meaning"),
    "avg_sent_len":      ("Avg sentence length", "Extremely long = potentially obfuscatory"),
}


def linguistic_red_flags(
    feat_dict: dict,
    threshold: float = 0.25,
) -> List[dict]:
    """Return a list of red-flag dicts for features that diverge toward fake."""
    flags = []
    for key, (label, desc) in FEATURE_DESCRIPTIONS.items():
        val = feat_dict.get(key, 0.0)
        fake_m = _FAKE_MEANS.get(key, 0.0)
        real_m = _REAL_MEANS.get(key, 0.0)
        span = abs(fake_m - real_m) or 1.0
        # normalised distance toward fake direction
        dist_fake = (val - real_m) / span  if fake_m > real_m else (real_m - val) / span
        if dist_fake > threshold:
            severity = "high" if dist_fake > 0.8 else "medium"
            flags.append({
                "feature": label,
                "description": desc,
                "value": round(val, 3),
                "dist": round(dist_fake, 3),
                "severity": severity,
            })
    flags.sort(key=lambda x: -x["dist"])
    return flags[:5]


# ── Live reasoning ────────────────────────────────────────────────────────────

def _score_signals(
    res: Dict,
    word_scores: Optional[List[Tuple[str, float]]],
) -> Dict[str, float]:
    """Return a strength score (0–1) for each explainability signal."""
    ld       = res["ling_dict"]
    per_stage = res["per_stage"]
    rob_pr   = per_stage.get("RoBERTa", {})

    # RoBERTa certainty: how far from 0.5 is its dominant probability
    rob_strength = abs(rob_pr.get("fake", 0.5) - 0.5) * 2 if rob_pr else 0.0

    # Stage agreement: fraction of stages that agree with the final verdict
    final_is_fake = res["class_idx"] in (0, 1)
    agreement = sum(
        1 for v in per_stage.values()
        if (v["fake"] > 0.5) == final_is_fake
    ) / max(len(per_stage), 1)

    # Linguistic strength: strongest red-flag dist score (0 if none), capped at 1.0
    flags = res.get("ling_flags", [])
    ling_strength = min(flags[0]["dist"], 1.0) if flags else 0.0

    # LIME strength: max absolute word score
    lime_strength = 0.0
    if word_scores:
        lime_strength = max((abs(s) for _, s in word_scores), default=0.0)
        # normalise: LIME scores rarely exceed 0.3 for TF-IDF
        lime_strength = min(lime_strength / 0.3, 1.0)

    return {
        "roberta":   rob_strength,
        "agreement": agreement,
        "linguistic": ling_strength,
        "lime":      lime_strength,
    }


def generate_reasoning(
    res: Dict,
    word_scores: Optional[List[Tuple[str, float]]] = None,
) -> str:
    """Build a signal-led, live explanation whose structure adapts to whichever
    evidence type is strongest for the submitted text."""
    class_idx  = res["class_idx"]
    class_name = res["class_name"]
    confidence = res["confidence"]
    p3         = res["p3"]
    ld         = res["ling_dict"]
    flags      = res["ling_flags"]
    per_stage  = res["per_stage"]
    p_fake     = res["p_fake"]
    p_real     = res["p_real"]

    strengths = _score_signals(res, word_scores)
    # ranked strongest → weakest
    order = sorted(strengths, key=lambda k: -strengths[k])
    dominant = order[0]

    # ── shared computed values ────────────────────────────────────────────
    rob_pr      = per_stage.get("RoBERTa", {})
    stage_votes = {k: "fake" if v["fake"] > 0.5 else "real"
                   for k, v in per_stage.items()}
    fake_voters = [k for k, v in stage_votes.items() if v == "fake"]
    real_voters = [k for k, v in stage_votes.items() if v == "real"]

    exclaim = int(ld.get("exclaim_count", 0))
    upper   = ld.get("upper_ratio", 0)
    vader_c = ld.get("vader_compound", 0)
    fog     = ld.get("gunning_fog", 0)
    lex     = ld.get("lexical_diversity", 0)

    fake_words = [w for w, s in (word_scores or []) if s > 0.05][:5]
    real_words = [w for w, s in (word_scores or []) if s < -0.05][:4]

    parts: List[str] = []

    # ══════════════════════════════════════════════════════════════════════
    # VERDICT — phrasing varies by confidence tier and dominant signal
    # ══════════════════════════════════════════════════════════════════════
    if confidence >= 0.90:
        tier = "high"
    elif confidence >= 0.65:
        tier = "medium"
    else:
        tier = "low"

    if dominant == "roberta" and tier == "high":
        parts.append(
            f"The fine-tuned RoBERTa model is the clearest signal here — "
            f"it is **{confidence:.0%} confident** this is **{class_name}**, "
            f"and the ensemble agrees."
        )
    elif dominant == "linguistic" and tier == "high":
        top_flag = flags[0]["feature"] if flags else "stylistic patterns"
        parts.append(
            f"The strongest signal comes from the text's own language: "
            f"**{top_flag}** drives a **{confidence:.0%}** classification as **{class_name}**."
        )
    elif dominant == "lime" and fake_words and tier != "low":
        parts.append(
            f"Specific word choices are the dominant indicator — "
            f"the ensemble is **{confidence:.0%} confident** this is **{class_name}**."
        )
    elif tier == "low":
        parts.append(
            f"The models are uncertain ({confidence:.0%} confidence), "
            f"but lean toward **{class_name}**. Treat this result with caution."
        )
    else:
        parts.append(
            f"The combined model is **{confidence:.0%} confident** this content "
            f"is **{class_name}**."
        )

    # ══════════════════════════════════════════════════════════════════════
    # BUILD signal blocks, ordered by strength
    # ══════════════════════════════════════════════════════════════════════
    def _block_roberta():
        if not rob_pr:
            return None
        rob_dom = "fake" if rob_pr["fake"] > rob_pr["real"] else "real"
        rob_gap = abs(rob_pr["fake"] - rob_pr["real"])
        if rob_gap > 0.6:
            certainty = "decisively"
        elif rob_gap > 0.3:
            certainty = "clearly"
        else:
            certainty = "marginally"
        return (
            f"RoBERTa (fine-tuned, 98.5 % accurate) {certainty} scores this as **{rob_dom}** "
            f"— P(fake) = {rob_pr['fake']:.2f}, P(real) = {rob_pr['real']:.2f}."
        )

    def _block_agreement():
        if len(fake_voters) == 4:
            return (
                "Every detection stage — TF-IDF, Linguistic, RoBERTa, and the "
                "stacked Ensemble — independently flags this as potentially false."
            )
        if len(real_voters) == 4:
            return "All four detection stages agree: the text reads as credible."
        if fake_voters and real_voters:
            split_desc = (
                f"**{len(fake_voters)}/4 stages** lean fake ({', '.join(fake_voters)}); "
                f"{', '.join(real_voters) or 'none'} lean real — "
            )
            if len(fake_voters) > len(real_voters):
                split_desc += "the weight of evidence points toward false content."
            else:
                split_desc += "the evidence is mixed."
            return split_desc
        return None

    def _block_linguistic():
        sentences: List[str] = []
        if exclaim >= 2:
            opener = "Found" if exclaim >= 5 else "Contains"
            sentences.append(
                f"{opener} **{exclaim} exclamation mark{'s' if exclaim > 1 else ''}** "
                f"— a marker of sensationalist or emotionally manipulative writing"
            )
        if upper > 0.06:
            intensity = "heavily" if upper > 0.15 else "notably"
            sentences.append(
                f"{intensity} elevated ALL-CAPS usage (**{upper:.0%}**) — "
                f"associated with urgency framing and propaganda"
            )
        if vader_c < -0.3:
            sentences.append(
                f"Strongly negative tone (**VADER compound = {vader_c:.2f}**) — "
                f"fear/anger-inducing language is a common disinformation pattern"
            )
        elif vader_c > 0.3 and class_idx == 2:
            sentences.append(
                f"Measured, positive tone (**VADER compound = {vader_c:.2f}**) — "
                f"consistent with factual reporting"
            )
        if fog > 16:
            sentences.append(
                f"Very high readability complexity (**Gunning Fog = {fog:.1f}**) — "
                f"convoluted phrasing can be used to obscure false claims"
            )
        if lex > 0.85:
            sentences.append(
                f"Unusually high lexical diversity (**{lex:.2f}**) — "
                f"may indicate copy-pasted fragments or AI-generated prose"
            )
        if sentences:
            if dominant == "linguistic":
                lead = "**The text's own language is the primary red flag:** "
            else:
                lead = "**Linguistic evidence:** "
            return lead + "; ".join(sentences) + "."
        if class_idx == 2:
            return (
                f"The prose is calm and measured (VADER {vader_c:.2f}, "
                f"{exclaim} exclamation mark{'s' if exclaim != 1 else ''}, "
                f"{upper:.0%} ALL-CAPS) — typical of reliable reporting."
            )
        return None

    def _block_lime():
        if not word_scores:
            return None
        if fake_words and class_idx in (0, 1):
            if dominant == "lime":
                return (
                    f"Word-level analysis is the strongest driver: **{', '.join(fake_words)}** "
                    f"pushed the model most strongly toward a false-content verdict."
                )
            return (
                f"Key words pushing toward false content: **{', '.join(fake_words)}**."
            )
        if real_words and class_idx == 2:
            if dominant == "lime":
                return (
                    f"The vocabulary itself is the clearest credibility signal: "
                    f"**{', '.join(real_words)}** pulled strongly toward real content."
                )
            return (
                f"Words anchoring this toward credible content: **{', '.join(real_words)}**."
            )
        if fake_words:
            return (
                f"Words like **{', '.join(fake_words)}** pushed toward fake, "
                f"but the overall evidence outweighed them."
            )
        return None

    def _block_nuance():
        if class_idx == 0:
            p_dis, p_mis = p3[0], p3[1]
            margin = p_dis - p_mis
            if margin > 0.3:
                return (
                    f"Within the fake-content spectrum, **Disinformation** ({p_dis:.0%}) "
                    f"is strongly favoured over Misinformation ({p_mis:.0%}) — "
                    f"suggesting intentional fabrication rather than honest error."
                )
            return (
                f"The model leans **Disinformation** ({p_dis:.0%}) over "
                f"Misinformation ({p_mis:.0%}), though the distinction is uncertain."
            )
        if class_idx == 1:
            p_dis, p_mis = p3[0], p3[1]
            margin = p_mis - p_dis
            if margin > 0.3:
                return (
                    f"Within the fake-content spectrum, **Misinformation** ({p_mis:.0%}) "
                    f"dominates over Disinformation ({p_dis:.0%}) — the content may spread "
                    f"inaccuracies without being a deliberate fabrication."
                )
            return (
                f"Misinformation ({p_mis:.0%}) edges out Disinformation ({p_dis:.0%}) — "
                f"misleading but not necessarily intentionally deceptive."
            )
        return None

    block_fns = {
        "roberta":    _block_roberta,
        "agreement":  _block_agreement,
        "linguistic": _block_linguistic,
        "lime":       _block_lime,
    }

    # Emit blocks in strength order; always append nuance last
    for signal in order:
        blk = block_fns[signal]()
        if blk:
            parts.append(blk)

    nuance = _block_nuance()
    if nuance:
        parts.append(nuance)

    return "  \n".join(parts)
