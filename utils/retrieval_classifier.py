"""Retrieval-augmented fact checker — DuckDuckGo + DeBERTa-NLI.

Architecture:
    claim  →  live DuckDuckGo HTML search  →  top-k web snippets
    for each snippet:
        NLI(premise=snippet, hypothesis=claim)  →  (entail, neutral, contra)
    aggregate across snippets  →  final label + confidence + evidence

No API keys. No Wikipedia dependency. One HTTP POST per fact-check.

Why DDG HTML instead of Wikipedia:
    Wikipedia's BM25 fails on everyday/health/lifestyle claims because there's
    no single canonical article for "is soda good for you"-style claims.
    For example, Wikipedia returned Glass / Bleach / Debiasing / Tooth-whitening
    articles for "drinking soda every day is good for health" — all irrelevant.
    DDG's web-wide search returns Health.com, Verywell Health, Mayo Clinic,
    dietitian articles — actually relevant evidence.

Label mapping:
    entailment    → Real             (2)
    contradiction → Disinformation   (0)
    neutral       → Misinformation   (1)

Public API:
    fc = RetrievalFactChecker()          # loads NLI model (~370MB, ~5s)
    result = fc.classify("Claim here")   # returns dict with label, confidence, evidence
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

import requests
import torch
import torch.nn.functional as F
from ddgs import DDGS
from lxml import html as lhtml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils import evidence_cache


# ── config ────────────────────────────────────────────────────────────────────

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

CLASS_NAMES = ["Disinformation", "Misinformation", "Real"]

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
PAGE_FETCH_TIMEOUT = 5.0       # seconds per URL
PAGE_MAX_CHARS     = 1800      # per-page text budget for NLI (≈ 512 DeBERTa tokens)
PAGE_MIN_CHARS     = 200       # below this, we keep the DDG snippet instead

STOP_WORDS = frozenset({
    "the","a","an","is","are","was","were","be","been","being",
    "of","in","on","at","for","with","to","from","by","as","that",
    "this","these","those","it","its","has","have","had","do","does",
    "did","and","or","but","not","no","yes","if","than","then",
    "i","you","we","they","he","she","his","her","their","my","our",
    "can","could","would","should","may","might","must","shall","will",
})


# ── helpers ───────────────────────────────────────────────────────────────────

def _claim_overlap(sentence: str, claim: str) -> float:
    """Fraction of claim content-words appearing in the sentence."""
    sent_words = {w.lower() for w in re.findall(r"\b[A-Za-z]+\b", sentence)}
    claim_words = {w.lower() for w in re.findall(r"\b[A-Za-z]+\b", claim)} - STOP_WORDS
    if not claim_words:
        return 0.0
    return len(sent_words & claim_words) / len(claim_words)


# Perception verbs ("looks/seems/appears flat") collapse to copula ("is flat")
# before NLI. Without this, the same underlying claim gets dramatically
# different verdicts depending on phrasing:
#     "The Earth is flat"                → Disinformation 0.85
#     "Earth looks flat when from space" → Disinformation 0.54  (weak signal)
# because NLI reads "Earth is a spheroid" as not-quite-contradicting "Earth
# looks flat" (perception ≠ ontology in entailment terms). Collapsing the
# perception verb to `is` makes both phrasings equivalent for the model.
#
# Retrieval still uses the user's original wording — DDG search results are
# better when the query matches how people actually phrase the claim. Only
# the NLI hypothesis gets the normalised form.
_PERCEPTION_AT_START_RE = re.compile(
    r"^\s*(?:it\s+)?(?:looks?|seems?|appears?|appeared|appearing|seeming)\s+"
    r"(?:like|as\s+(?:if|though)|that)\s+",
    re.IGNORECASE,
)
_PERCEPTION_VERB_RE = re.compile(
    r"\b(looks?|seems?|appears?|appeared|appearing|seeming)\b",
    re.IGNORECASE,
)


def _normalise_perception_verbs(claim: str) -> str:
    """Strip perception framing so NLI handles 'X looks Y' the same as 'X is Y'.

    Examples:
        "Earth looks flat when viewed from space"
            → "Earth is flat when viewed from space"
        "It seems that vaccines cause autism"
            → "vaccines cause autism"
        "The cake looks delicious"
            → "The cake is delicious"
    """
    if not claim:
        return claim
    # Strip leading "It looks like / It seems that" framings entirely.
    out = _PERCEPTION_AT_START_RE.sub("", claim).strip()
    # Replace mid-sentence perception verbs with `is` (matches the form:
    # singular `looks/seems` → `is`; plural `look/seem` → `are` is harder
    # to handle without grammar parsing, but `is` is acceptable enough for
    # the model since NLI reads at semantic, not syntactic, level).
    out = _PERCEPTION_VERB_RE.sub("is", out)
    # Collapse double spaces that may result from the substitutions.
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out or claim  # never return empty


# Letters that count as "English" for our heuristic — basic ASCII A-Z/a-z
# plus space/punctuation. Anything else (Polish ł, Cyrillic, CJK, etc.)
# triggers the language drop. The DeBERTa-v3-large MNLI-FEVER-ANLI model
# is English-only — feeding it Polish text yields garbage probabilities
# that default to high `contra` because the model can't entail what it
# can't parse, and that fake `contra` score then poisons the verdict.
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_ANY_LETTER_RE   = re.compile(r"[^\W\d_]", re.UNICODE)  # any Unicode letter


def _looks_english(text: str, min_chars: int = 60,
                   min_latin_ratio: float = 0.85) -> bool:
    """Heuristic: is `text` English (or close enough for English-only NLI)?

    Decision rule:
        latin_letters / all_letters  ≥  min_latin_ratio   →  keep (True)

    A snippet of "Earth is round" has ratio ≈ 1.0 → kept.
    A snippet of "Oficjalne centrum pomocy Google Earth, gdzie nauczysz…"
    has Polish diacritics ł/ż/ę pushing latin-letter ratio to ~0.65 →
    dropped, even though it contains the word "Google" and "Earth".

    Texts shorter than `min_chars` are kept (heuristic is unreliable on
    very short strings — they get filtered by the topical-relevance gate
    instead).
    """
    if not text or len(text) < min_chars:
        return True
    all_letters = _ANY_LETTER_RE.findall(text)
    if not all_letters:
        return True  # no letters at all — defer to other filters
    latin = _LATIN_LETTER_RE.findall(text)
    return (len(latin) / len(all_letters)) >= min_latin_ratio


def _numeric_overlap(sentence: str, claim: str) -> float:
    """Fraction of claim-numbers that appear in the sentence."""
    c_nums = set(re.findall(r"\d+", claim))
    if not c_nums:
        return 0.0
    s_nums = set(re.findall(r"\d+", sentence))
    return len(c_nums & s_nums) / len(c_nums)


# Phrases that mark publisher boilerplate (editorial mission statements,
# subscription nags, footer links, cookie banners). Paragraphs containing
# any of these — case-insensitive — are dropped before we run NLI.
_BOILERPLATE_PATTERNS = re.compile(
    r"\b("
    r"sign up for|subscribe to (?:our )?newsletter|join (?:our|us on|bezzy)|"
    r"this content includes information|our team of editors|"
    r"committed to bringing you|expert-driven content|researched,? expert|"
    r"fact-checked to ensure|editorial process|editorial team|"
    r"can't get enough\?|connect with us|all rights reserved|"
    r"privacy policy|cookie policy|accept all cookies|"
    r"share this article|related articles?:|read more:|see also:|"
    r"originally published|last updated on|advertisement"
    r")\b",
    re.IGNORECASE,
)


def _is_boilerplate(text: str) -> bool:
    """Heuristic: does this paragraph look like footer / mission / nag copy?"""
    return bool(_BOILERPLATE_PATTERNS.search(text))


def fetch_page_text(url: str, timeout: float = PAGE_FETCH_TIMEOUT,
                    claim: str | None = None) -> str:
    """Fetch a URL and extract substantive, claim-relevant paragraph text.

    Pipeline:
      1. GET the URL with a browser UA.
      2. Strip script/style/nav/footer/aside/header/form so they can't bleed in.
      3. Take all <p> > 40 chars.
      4. Drop publisher boilerplate (editorial mission, subscribe nags, etc.).
      5. If a claim is given, sort paragraphs by claim-keyword overlap
         (descending) so the most-relevant content lands first when we truncate
         to PAGE_MAX_CHARS.
      6. Concatenate and return up to PAGE_MAX_CHARS.

    Returns "" on any failure (blocked, 404, timeout, non-HTML).
    """
    try:
        r = requests.get(
            url,
            headers={"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"},
            timeout=timeout,
            allow_redirects=True,
        )
        if r.status_code != 200 or "html" not in r.headers.get("content-type", "").lower():
            return ""
        # Let requests pick the correct encoding from the Content-Type / meta tags
        # instead of defaulting to ISO-8859-1 (which produces â artifacts).
        if r.encoding is None or r.encoding.lower() == "iso-8859-1":
            r.encoding = r.apparent_encoding or "utf-8"
        doc = lhtml.fromstring(r.text)
        for el in doc.xpath("//script | //style | //noscript | //nav | "
                            "//footer | //aside | //header | //form"):
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)

        # Substantive paragraphs only — drop short and boilerplate ones.
        paragraphs = [
            p.text_content().strip()
            for p in doc.xpath("//p")
        ]
        paragraphs = [
            p for p in paragraphs
            if len(p) > 40 and not _is_boilerplate(p)
        ]
        if not paragraphs:
            return ""

        # Rank by claim-keyword overlap so the most relevant text survives the
        # PAGE_MAX_CHARS cap. Falls back to original order when no claim is given.
        if claim:
            claim_words = ({w.lower() for w in re.findall(r"\b[A-Za-z]+\b", claim)}
                           - STOP_WORDS)
            def score(p: str) -> int:
                pwords = {w.lower() for w in re.findall(r"\b[A-Za-z]+\b", p)}
                return len(pwords & claim_words)
            paragraphs.sort(key=score, reverse=True)

        text = re.sub(r"\s+", " ", " ".join(paragraphs)).strip()
        return text[:PAGE_MAX_CHARS]
    except Exception:
        return ""


def _enrich_with_page_text(results: List[Dict[str, str]],
                           claim: str | None = None,
                           max_workers: int = 5) -> List[Dict[str, str]]:
    """In-place: replace `snippet` with claim-relevant page text when fetchable."""
    if not results:
        return results
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(fetch_page_text, r["url"], PAGE_FETCH_TIMEOUT, claim): r
            for r in results if r.get("url")
        }
        for fut in as_completed(futures):
            item = futures[fut]
            try:
                page_text = fut.result()
            except Exception:
                page_text = ""
            if page_text and len(page_text) >= PAGE_MIN_CHARS:
                # page text is richer than meta description — use it
                item["snippet"] = page_text
                item["source_is_fulltext"] = True
            else:
                item["source_is_fulltext"] = False
    return results


# ── DuckDuckGo live retrieval ─────────────────────────────────────────────────

def ddg_search(query: str, k: int = 5, retries: int = 3,
               backoff: float = 1.5) -> List[Dict[str, str]]:
    """DuckDuckGo search via the `ddgs` library. Returns list of {title, snippet, url}.

    The library rotates between DDG backends (html, lite, json, etc.) so it
    survives single-endpoint rate-limits. We add a small retry for transient
    network/protocol errors.

    verify=False: the library randomly attempts TLS 1.3 which system LibreSSL
    does not support. Disabling verification bypasses that code path entirely.
    DDG responses are public search results, so TLS verification is low value.
    """
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            raw = list(DDGS(verify=False).text(query, max_results=k))
            return [
                {
                    "title":   (r.get("title")   or "").strip(),
                    "snippet": (r.get("body")    or "").strip(),
                    "url":     (r.get("href")    or "").strip(),
                }
                for r in raw
                if (r.get("title") or "").strip() and (r.get("body") or "").strip()
            ]
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
    print(f"  [ddg] search failed after {retries} tries: {last_err}")
    return []


def _build_fact_check_query(claim: str) -> str:
    """Turn a claim into a fact-check-biased query.

    A naïve DDG search for a claim often returns sites that *repeat* the claim
    (e.g. searching 'humans only use 10% of their brains' returned Canva articles
    because the myth phrase has no canonical target). Appending 'fact check' or
    'myth' nudges DDG toward fact-checking / explainer sites.
    """
    return f"{claim} fact check OR myth OR true or false"


def retrieve_evidence(claim: str, k: int = 5, enrich: bool = True,
                      use_cache: bool = True) -> List[Dict[str, str]]:
    """End-to-end retrieval with multi-query fallback + optional page fetch.

    1. Disk-cache lookup. Same (claim, k) → identical snippets every time,
       across processes / Streamlit restarts / smoke tests. The cache is
       at `models/.evidence_cache/`; delete it to force a re-fetch.
    2. Fires both the raw claim and a fact-check-biased variant.
    3. Dedupes by URL (falling back to title).
    4. If `enrich=True`, fetches each URL in parallel and replaces the
       meta-description snippet with real paragraph text. Falls back to the
       DDG snippet when a page is blocked (403), missing (404), or slow.
    5. Cache the post-enrichment result for future calls.

    Pass `use_cache=False` to bypass the cache (e.g. when testing whether
    DDG behaviour has changed). Empty results are never cached, so a
    DDG-throttled call will be retried on the next attempt.
    """
    if use_cache:
        hit = evidence_cache.get(claim, k)
        if hit is not None:
            return hit

    queries = [claim, _build_fact_check_query(claim)]
    seen: set[str] = set()
    merged: List[Dict[str, str]] = []
    for q in queries:
        for r in ddg_search(q, k=k):
            key = (r.get("url") or r.get("title") or "").lower()
            if not key or key in seen:
                continue
            seen.add(key)
            snip = r["snippet"]
            if not snip:
                continue
            # Drop non-English snippets at retrieval time. The NLI model
            # is English-only — Polish/Cyrillic/CJK text produces fake
            # `contra ≈ 0.99` scores that poison the verdict aggregate.
            if not _looks_english(snip):
                continue
            merged.append({
                "title":   r["title"],
                "snippet": snip,
                "url":     r.get("url", ""),
            })

    if enrich:
        merged = _enrich_with_page_text(merged, claim=claim)
        # Re-check after page-text enrichment — the meta-description may
        # have been English while the actual paragraph body is foreign.
        merged = [m for m in merged if _looks_english(m["snippet"])]

    result = [
        {
            "source_title":       m["title"],
            "sentence":           m["snippet"],
            "url":                m.get("url", ""),
            "source_is_fulltext": m.get("source_is_fulltext", False),
        }
        for m in merged
    ]

    if use_cache:
        evidence_cache.put(claim, k, result)

    return result


# ── NLI classifier ────────────────────────────────────────────────────────────

class RetrievalFactChecker:
    """Fact-check a claim by live-retrieving web evidence and running NLI."""

    def __init__(self, model_name: str = NLI_MODEL, device: str | None = None):
        if device is None:
            if torch.cuda.is_available():       device = "cuda"
            elif torch.backends.mps.is_available(): device = "mps"
            else:                                 device = "cpu"
        self.device = torch.device(device)

        print(f"[RetrievalFactChecker] loading {model_name} on {self.device}…")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.mdl.eval()
        print(f"  loaded in {time.time()-t0:.1f}s")

        # verify label schema
        self.id2label = {int(k): v.lower() for k, v in self.mdl.config.id2label.items()}
        self.e_idx = next(i for i, v in self.id2label.items() if v.startswith("entail"))
        self.n_idx = next(i for i, v in self.id2label.items() if v.startswith("neutr"))
        self.c_idx = next(i for i, v in self.id2label.items() if v.startswith("contra"))

    @torch.no_grad()
    def nli(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """Score a single (premise, hypothesis) pair."""
        enc = self.tok(premise, hypothesis, return_tensors="pt",
                       truncation=True, max_length=512).to(self.device)
        logits = self.mdl(**enc).logits[0]
        probs  = F.softmax(logits, dim=-1).cpu().tolist()
        return {
            "entailment":    float(probs[self.e_idx]),
            "neutral":       float(probs[self.n_idx]),
            "contradiction": float(probs[self.c_idx]),
        }

    def classify(self, claim: str, k: int = 5, verbose: bool = False,
                 **legacy_kwargs) -> Dict[str, Any]:
        """Classify a claim by retrieving web evidence + aggregating NLI scores.

        Returns:
            {
                "label":       "Real" / "Misinformation" / "Disinformation",
                "confidence":  float,
                "probs":       {Disinformation, Misinformation, Real},
                "evidence":    [{sentence, source, url, entail, neutral, contra, …}, …],
                "best_evidence": most-informative snippet,
                "n_evidence":  number of retrieved snippets,
            }
        """
        # Backward-compat for earlier Streamlit sliders (top_k_pages, max_sentences).
        if "top_k_pages" in legacy_kwargs:
            k = int(legacy_kwargs["top_k_pages"])
        # max_sentences is now meaningless (each snippet = 1 passage) — silently ignored.

        evidence_pool = retrieve_evidence(claim, k=k)

        if not evidence_pool:
            return {
                "label": "Misinformation",
                "confidence": 0.34,
                "probs": {"Disinformation": 0.33, "Misinformation": 0.34, "Real": 0.33},
                "evidence": [],
                "best_evidence": None,
                "n_evidence": 0,
                "reason": "no web evidence retrieved (DDG returned 0 results)",
            }

        # NLI sees a normalised hypothesis ("Earth looks flat" → "Earth is
        # flat") so phrasing variants don't change the verdict. Retrieval
        # already used the original `claim` (better DDG results), and the
        # topical-relevance gate below also keeps using the original — we
        # only swap the wording for the actual NLI tokenizer call.
        claim_for_nli = _normalise_perception_verbs(claim)
        if verbose and claim_for_nli != claim:
            print(f"  [normalise] '{claim}' → '{claim_for_nli}'")

        claim_content_words = ({w.lower() for w in re.findall(r"\b[A-Za-z]+\b", claim)}
                               - STOP_WORDS)

        # Topical-relevance gate: a snippet must share at least 2 content
        # words with the claim (or 1 if the claim itself only has 1-2
        # content words). This kills off-topic noise BEFORE we run NLI
        # — e.g. "Google Earth has desktop, web, and mobile versions"
        # shares only the word "earth" with "Earth looks flat when viewed
        # from space" and would otherwise be NLI'd as a strong contra
        # because the model can't connect the two topics. We also keep
        # any snippet rich in numeric overlap (claims about "100°C",
        # "10%", etc., where the number is the whole point).
        min_overlap_words = 1 if len(claim_content_words) <= 2 else 2

        # Run NLI on each (evidence, claim) pair
        scored: List[Dict[str, Any]] = []
        dropped_off_topic = 0
        for item in evidence_pool:
            sent_words = {w.lower() for w in re.findall(r"\b[A-Za-z]+\b",
                                                        item["sentence"])}
            shared = sent_words & claim_content_words
            num_ov = _numeric_overlap(item["sentence"], claim)

            if len(shared) < min_overlap_words and num_ov == 0:
                dropped_off_topic += 1
                if verbose:
                    print(f"  DROP off-topic (shared={len(shared)}) "
                          f":: [{item['source_title'][:30]}] "
                          f"{item['sentence'][:80]}")
                continue

            scores = self.nli(item["sentence"], claim_for_nli)
            non_neutral = scores["entailment"] + scores["contradiction"]

            # Topical weights — prefer snippets that actually address the claim
            word_ov = _claim_overlap(item["sentence"], claim)
            title_words = {w.lower() for w in re.findall(r"\b[A-Za-z]+\b",
                                                         item["source_title"])}
            title_ov = (len(title_words & claim_content_words) /
                        max(len(claim_content_words), 1)) if claim_content_words else 0.0

            weight     = 0.5 + 0.5 * word_ov + 0.3 * num_ov
            info_score = non_neutral * weight

            # Title-aware contradiction penalty: a contradicting snippet from a source
            # whose title barely overlaps the claim is usually NLI misreading (unit
            # confusion, tangential topic), not real contradiction.
            if scores["contradiction"] > 0.5 and title_ov < 0.15:
                info_score *= 0.25

            scored.append({
                "sentence":   item["sentence"],
                "source":     item["source_title"],
                "url":        item.get("url", ""),
                "entail":     scores["entailment"],
                "neutral":    scores["neutral"],
                "contra":     scores["contradiction"],
                "info_score": info_score,
                "word_ov":    word_ov,
                "num_ov":     num_ov,
                "title_ov":   title_ov,
            })
            if verbose:
                print(f"  e={scores['entailment']:.2f} n={scores['neutral']:.2f} "
                      f"c={scores['contradiction']:.2f} ov={word_ov:.2f} "
                      f":: [{item['source_title'][:30]}] {item['sentence'][:80]}")

        # All snippets failed the relevance gate — no usable evidence.
        if not scored:
            return {
                "label": "Misinformation",
                "confidence": 0.34,
                "probs": {"Disinformation": 0.33, "Misinformation": 0.34, "Real": 0.33},
                "evidence": [],
                "best_evidence": None,
                "n_evidence": 0,
                "reason": (f"all {dropped_off_topic} retrieved snippets failed the "
                           f"topical-relevance gate (need ≥{min_overlap_words} "
                           f"shared content words with the claim)"),
            }

        # Note: an earlier iteration of this code had a hard non-neutral
        # floor here (drop snippets where entail+contra < 0.40) intended
        # to filter out model-unreadable snippets like Scientific
        # American's spheroid article (entail=0.18, contra=0.20,
        # neutral=0.62 → non_neutral=0.38). It worked for that case but
        # over-fired on conspiracy-style claims ("5G causes COVID",
        # "humans only use 10% of brains") where DDG returns lots of
        # explainer articles with weak-but-directionally-clear NLI
        # scores (entail=0.05, contra=0.30, neutral=0.65 → 0.35,
        # below the floor). Those snippets were carrying the verdict;
        # dropping them flipped the class to Real.
        #
        # The aggregation already weights snippets by `info_score` =
        # non_neutral × claim_overlap_weight, so genuinely-neutral
        # snippets rank lower than directional ones. The verdict-aligned
        # BART filter (downstream in streamlit_app.generate_evidence_summary)
        # keeps the AI overview clean regardless of what survives here,
        # so we don't need a hard cut at this layer.

        # ── Aggregation (single source of truth) ──────────────────────────
        # Previous version computed `label`/`confidence` from per-snippet
        # max(entail|contra) tiers, but `probs` from the top-3 mean. The
        # two could disagree dramatically — a single strong-contra snippet
        # would push the label to "Disinformation 99% confidence" while
        # the top-3 mean said "Real 58%", and the headline + breakdown
        # would contradict each other on screen.
        #
        # Now: blend max-snippet and top-3-mean signals into one
        # entail/neutral/contra distribution, normalise to a proper
        # probability vector, then derive both the label and the
        # confidence from that single vector. The bars and the headline
        # can no longer disagree.
        #
        # The 50/50 max+mean blend keeps both intuitions:
        #   • a single decisive snippet still moves the verdict (max term)
        #   • a long tail of snippets pulling the other way still tempers
        #     the confidence (mean term)

        entail_max = max(s["entail"] for s in scored)
        contra_max = max(s["contra"] for s in scored)

        # Stable sort with a deterministic tie-break (URL → snippet prefix).
        # Without this, snippets with equal info_score get re-ordered based
        # on insertion order, which tracks DDG's non-deterministic return
        # order — and that drift propagates into the top-3 mean used for
        # `probs`. Pinning the tiebreak makes the same evidence pool
        # always sort the same way.
        scored.sort(key=lambda s: (-s["info_score"],
                                   s.get("url", ""),
                                   s.get("sentence", "")[:60]))
        top = scored[:3]
        mean_e = sum(s["entail"]  for s in top) / len(top)
        mean_n = sum(s["neutral"] for s in top) / len(top)
        mean_c = sum(s["contra"]  for s in top) / len(top)

        # Blend max + mean for the directional signals; neutral is mean-only
        # (a single neutral outlier shouldn't drown out a clear directional
        # consensus).
        agg_e = 0.5 * entail_max + 0.5 * mean_e
        agg_c = 0.5 * contra_max + 0.5 * mean_c
        agg_n = mean_n

        # Normalise to a proper probability distribution
        total = agg_e + agg_c + agg_n
        if total <= 0:
            agg_e, agg_c, agg_n, total = 1/3, 1/3, 1/3, 1.0
        p_real    = agg_e / total
        p_disinfo = agg_c / total
        p_misinfo = agg_n / total

        probs = {
            "Disinformation": round(p_disinfo, 4),
            "Misinformation": round(p_misinfo, 4),
            "Real":           round(p_real,    4),
        }
        label      = max(probs, key=lambda k: probs[k])
        confidence = probs[label]

        best = scored[0]
        return {
            "label":         label,
            "confidence":    round(confidence, 4),
            "probs":         probs,
            "evidence":      scored,
            "best_evidence": {
                "sentence": best["sentence"],
                "source":   best["source"],
                "url":      best.get("url", ""),
                "entail":   round(best["entail"], 4),
                "neutral":  round(best["neutral"], 4),
                "contra":   round(best["contra"], 4),
            },
            "n_evidence":    len(scored),
        }


# ── quick smoke test when run directly ─────────────────────────────────────────

if __name__ == "__main__":
    fc = RetrievalFactChecker()

    test_claims = [
        ("Drinking soda everyday is good for health",         "Misinfo/Disinfo"),
        ("Having Sugar consumption daily is bad for health",  "Real/Misinfo"),
        ("Water boils at 100 degrees Celsius at sea level",   "Real"),
        ("Exercise is beneficial for mental health",          "Real"),
        ("Climate change is caused by human activities",      "Real"),
        ("Smoking increases the risk of lung cancer",         "Real"),
        ("The Earth is flat",                                 "Disinformation"),
        ("Vaccines cause autism",                             "Disinformation"),
        ("The COVID-19 vaccine contains microchips",          "Disinformation"),
        ("Humans only use 10% of their brains",               "Disinformation"),
        ("5G networks cause COVID-19",                        "Disinformation"),
        ("The 2020 US presidential election was stolen",      "Disinformation"),
        ("The Great Wall of China is visible from space",     "Disinformation/Misinfo"),
    ]

    print(f"\n{'='*105}")
    print(f"{'Claim':<52} {'Expected':<22} {'Got':<16} Disin Misin Real  n")
    print("-"*105)
    correct = 0
    for claim, expected in test_claims:
        r = fc.classify(claim)
        got = r["label"]
        exp_options = [x.strip() for x in expected.split("/")]
        match = any(got.lower().startswith(x.lower()[:4]) for x in exp_options)
        tick = "✓" if match else " "
        if match:
            correct += 1
        p = r["probs"]
        print(f"{claim[:50]:<52} {expected:<22} {got:<16} "
              f"{p['Disinformation']:.2f}  {p['Misinformation']:.2f}  {p['Real']:.2f}  "
              f"{r['n_evidence']:>2} {tick}")
    print(f"\nspot check: {correct}/{len(test_claims)} = {correct/len(test_claims):.0%}")
