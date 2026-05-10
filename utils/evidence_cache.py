"""Disk-persistent retrieval cache for the fact-checker.

Why this exists:
    DuckDuckGo's HTML/lite/json backends rotate to dodge rate limits, and
    each one returns a slightly different snippet set for the same query.
    Result: the same claim re-classified five seconds apart can return
    Disinfo 0.85 / Disinfo 0.57 / Real 0.43 — same code, same model, same
    aggregator, just different snippets. For a demo this is unacceptable:
    a presenter clicks the example, sees one verdict, clicks again to
    show how it works, and gets a different verdict.

    The Streamlit-layer cache (`@st.cache_data`) was an in-memory
    1-hour LRU. Server restart → cache empty → next call re-hits DDG →
    new variance. Smoke tests, running in fresh Python processes, never
    hit the cache at all.

What we cache:
    The post-enrichment retrieval result — the list of snippets after
    page-text fetch, paragraph extraction, and language filtering.
    NLI is already deterministic given a fixed snippet pool, so caching
    retrieval is sufficient to make the entire pipeline reproducible.

Cache key:
    sha1(lower(strip(claim)) + "|" + str(k))[:16]
    — same claim hashes the same regardless of casing or stray spaces.
    Different `k` values get different cache entries (DDG result count
    affects the snippet pool meaningfully).

Storage:
    One small JSON file per claim under `models/.evidence_cache/`.
    Typical size: 5-30 KB. The directory grows monotonically — no TTL,
    no eviction. Delete the directory to force a full re-fetch.

When NOT to use the cache:
    - You're testing whether DDG behaviour changed for a claim
    - You suspect the cached snippets are stale (e.g. a viral claim
      where fact-check articles were added recently)
    Just `rm -rf models/.evidence_cache/` and retry.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# Cache lives next to other model artefacts so it's clearly part of the
# system's runtime state. Hidden (dot-prefix) so it doesn't clutter `ls`.
_CACHE_DIR = Path(__file__).resolve().parent.parent / "models" / ".evidence_cache"


def _normalise_claim(claim: str) -> str:
    """Same claim should hash the same regardless of casing / whitespace."""
    return " ".join(claim.lower().split())


def _key(claim: str, k: int) -> str:
    raw = f"{_normalise_claim(claim)}|{int(k)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _path(claim: str, k: int) -> Path:
    return _CACHE_DIR / f"{_key(claim, k)}.json"


def get(claim: str, k: int) -> Optional[List[Dict[str, Any]]]:
    """Return cached retrieval result for (claim, k), or None on cache miss."""
    p = _path(claim, k)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        return payload.get("evidence")
    except (OSError, json.JSONDecodeError):
        # Corrupt cache file — treat as a miss so the caller refreshes it.
        return None


def put(claim: str, k: int, evidence: List[Dict[str, Any]]) -> None:
    """Persist a retrieval result. Atomic-ish (write to temp, rename)."""
    if not evidence:
        # Don't cache empty results — DDG might have just been throttled
        # on this attempt; we want the next call to retry, not to keep
        # serving an empty pool from disk forever.
        return
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = _path(claim, k)
    tmp = p.with_suffix(".json.tmp")
    payload = {
        "claim": claim,
        "k": int(k),
        "evidence": evidence,
    }
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)  # atomic on POSIX


def clear() -> int:
    """Delete every cached entry. Returns the number of files removed."""
    if not _CACHE_DIR.exists():
        return 0
    n = 0
    for p in _CACHE_DIR.glob("*.json"):
        try:
            p.unlink()
            n += 1
        except OSError:
            pass
    return n


def stats() -> Dict[str, int]:
    """Diagnostic: how many cached entries, total bytes."""
    if not _CACHE_DIR.exists():
        return {"entries": 0, "bytes": 0}
    files = list(_CACHE_DIR.glob("*.json"))
    return {
        "entries": len(files),
        "bytes":   sum(f.stat().st_size for f in files),
    }
