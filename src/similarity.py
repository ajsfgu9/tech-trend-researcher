"""Real similarity engine: OpenRouter Embeddings API (cached in SQLite) + sparse corpus TF-IDF.

Never masquerades character n-gram heuristics as dense neural embeddings:
every similarity computation explicitly declares whether it used a dense
OpenRouter embedding model (default `qwen/qwen3-embedding-8b`) or `tfidf_bm25`.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import requests

from src.http_client import build_http_session
from src.security_utils import redact_secrets
from src.state_store import StateStore

log = logging.getLogger(__name__)

SUPPORTED_EMBEDDING_PROVIDERS = {"openrouter", "none"}
AUTH_FAILURE_STATUS_CODES = frozenset({401, 402, 403})
DEFAULT_AUTH_COOLDOWN_SECONDS = 3600.0
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_OPENROUTER_EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"

STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "for", "of", "in", "on", "to", "with", "by",
        "is", "are", "was", "were", "be", "been", "being", "as", "at", "from",
        "that", "this", "these", "those", "it", "its", "into", "over", "after",
        "under", "about", "more", "than", "how", "why", "what", "when", "where",
        "who", "new", "using", "used", "via", "can", "will", "not", "but", "all",
        "out", "has", "have", "had", "their", "they", "our", "your", "you", "we",
        "http", "https", "www", "com", "org", "github", "arxiv", "paper", "show",
    }
)

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-\.\+/]{1,}")

# Explicit safe singularization for 4-char technical plurals (avoids corrupting
# acronyms/terms such as `saas`, `blas`, `gbps`, `tbps`, `tops`, `mips`, `news`).
_SHORT_TECH_PLURALS: dict[str, str] = {
    "gpus": "gpu",
    "cpus": "cpu",
    "tpus": "tpu",
    "npus": "npu",
    "xpus": "xpu",
    "llms": "llm",
    "socs": "soc",
    "fabs": "fab",
    "labs": "lab",
    "dies": "die",
    "bits": "bit",
}

# Ordinary English & generic modifier stems that must never link two distinct hyphenated compounds
# (e.g., `state-of-the-art` vs `state-space`, `error-prone` vs `error-corrected`, `type-c` vs `type-n`,
# `self-driving` vs `self-attention`), while keeping real technical compound stems such as `cowos`,
# `hbm4`, `solid`, `chiplet`, `wafer`, `liquid`, `blackwell` eligible to match across variants.
_GENERIC_COMPOUND_STEMS = frozenset(
    {
        "self", "high", "low", "open", "real", "dual", "full", "half", "zero", "auto",
        "multi", "meta", "anti", "post", "semi", "micro", "macro", "nano", "ultra",
        "super", "cross", "inter", "intra", "over", "under", "data", "time", "long",
        "short", "fast", "deep", "wide", "fine", "well", "line", "base", "core", "edge",
        "next", "back", "side", "free", "soft", "hard", "mini", "mega", "single", "double",
        "triple", "large", "small", "first", "second", "third", "best", "scale", "level",
        "grade", "class", "stage", "phase", "layer", "based", "driven", "aware", "state",
        "error", "type", "model", "part", "plan", "group", "series", "power", "energy",
        "speed", "rate", "cost", "size", "form", "mode", "work", "life", "world", "user",
        "ready", "native", "centric", "oriented", "bound", "limited", "resistant",
        "tolerant", "capable", "enabled", "powered", "cooled", "backed", "hosted",
        "managed", "guided", "assisted", "focused", "specific", "related", "friendly",
        "heavy", "light", "rich", "poor", "only", "like", "style", "term", "step",
        "band", "path", "flow", "load", "test", "code", "tool", "task", "hand", "body",
        "face", "head", "foot", "mark", "word", "text", "name", "case", "rule", "note",
        "list", "view", "page", "site", "link", "node", "port", "host", "grid", "mesh",
        "ring", "tree", "graph", "block", "chain", "stack", "queue", "frame", "field",
        "space", "plane", "point", "range", "order", "value", "count", "index", "score",
        "rank", "ratio", "delta", "alpha", "beta", "gamma", "omega", "prone", "corrected",
    }
)


def normalize_embedding_provider(name: str | None) -> str:
    return (name or "").strip().lower()


def _normalize_single_token(raw: str) -> str:
    t = raw.strip(".-+/")
    if len(t) < 2 or t in STOPWORDS or t.isdigit():
        return ""
    if t in _SHORT_TECH_PLURALS:
        return _SHORT_TECH_PLURALS[t]
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is", "os", "ics", "-s")):
        t = t[:-1]
    return t


def tokenize_technical(text: str, split_hyphens: bool = True) -> list[str]:
    """Tokenize technical prose while preserving domain identifiers (hbm4, 2nm, cowos-l, fp4, c++)
    and emitting hyphenated sub-components so `CoWoS-L` matches `CoWoS` and `KV-cache` matches `KV cache`.

    TF-IDF vectors use `split_hyphens=False`: counting a compound and its parts would weigh
    hyphenated terms two or three times and move every cosine away from its calibrated cut-off.
    """
    raw_tokens = TOKEN_RE.findall((text or "").lower())
    cleaned: list[str] = []
    for tok in raw_tokens:
        t = _normalize_single_token(tok)
        if not t:
            continue
        cleaned.append(t)
        if split_hyphens and "-" in t:
            for part in t.split("-"):
                sub = _normalize_single_token(part)
                if sub and sub != t:
                    cleaned.append(sub)
    return cleaned


def compute_tfidf_sparse(
    texts: list[str],
) -> tuple[list[dict[str, float]], dict[str, float], list[frozenset[str]]]:
    """Build L2-normalized sparse corpus TF-IDF vectors (`dict[token, weight]`) and IDF dict.

    Avoids allocating a dense `(n_docs, vocab_size)` float32 NumPy array, which can exceed
    250-350 MB on multi-thousand-item DB corpora and trigger OOM kills on 1 GB droplets.
    """
    docs_tokens = [tokenize_technical(t, split_hyphens=False) for t in texts]
    token_sets = [frozenset(toks) for toks in docs_tokens]
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return [], {}, []

    df: Counter[str] = Counter()
    for tset in token_sets:
        for tok in tset:
            df[tok] += 1

    idf: dict[str, float] = {
        tok: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0
        for tok, count in df.items()
    }

    sparse_vecs: list[dict[str, float]] = []
    for toks in docs_tokens:
        if not toks:
            sparse_vecs.append({})
            continue
        tf = Counter(toks)
        weights = {tok: (1.0 + math.log(cnt)) * idf[tok] for tok, cnt in tf.items()}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm > 0.0:
            inv_norm = 1.0 / norm
            sparse_vecs.append({tok: w * inv_norm for tok, w in weights.items()})
        else:
            sparse_vecs.append({})

    return sparse_vecs, idf, token_sets


def sparse_cosine_similarity_matrix(
    rows_a: list[dict[str, float]],
    rows_b: list[dict[str, float]],
) -> np.ndarray:
    """Compute exact cosine similarity matrix between two lists of L2-normalized sparse vectors."""
    n_a = len(rows_a)
    n_b = len(rows_b)
    sim = np.zeros((n_a, n_b), dtype=np.float32)
    if n_a == 0 or n_b == 0:
        return sim

    postings: dict[str, list[tuple[int, float]]] = {}
    for j, vec_b in enumerate(rows_b):
        for tok, w_b in vec_b.items():
            postings.setdefault(tok, []).append((j, w_b))

    for i, vec_a in enumerate(rows_a):
        if not vec_a:
            continue
        acc: dict[int, float] = {}
        for tok, w_a in vec_a.items():
            plist = postings.get(tok)
            if not plist:
                continue
            for j, w_b in plist:
                acc[j] = acc.get(j, 0.0) + w_a * w_b
        for j, val in acc.items():
            if val > 1.0:
                sim[i, j] = 1.0
            elif val > 0.0:
                sim[i, j] = val

    return sim


def compute_tfidf_matrix(texts: list[str]) -> tuple[np.ndarray, dict[str, float], list[frozenset[str]]]:
    """Build real L2-normalized dense corpus TF-IDF vectors and IDF dictionary."""
    docs_tokens = [tokenize_technical(t, split_hyphens=False) for t in texts]
    token_sets = [frozenset(toks) for toks in docs_tokens]
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return np.zeros((0, 0), dtype=np.float32), {}, []

    df: Counter[str] = Counter()
    for tset in token_sets:
        for tok in tset:
            df[tok] += 1

    vocab = sorted(df.keys())
    vocab_idx = {tok: idx for idx, tok in enumerate(vocab)}
    idf: dict[str, float] = {
        tok: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0
        for tok, count in df.items()
    }

    mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row_i, toks in enumerate(docs_tokens):
        if not toks:
            continue
        tf = Counter(toks)
        for tok, cnt in tf.items():
            col_j = vocab_idx[tok]
            mat[row_i, col_j] = (1.0 + math.log(cnt)) * idf[tok]
        norm = float(np.linalg.norm(mat[row_i]))
        if norm > 0.0:
            mat[row_i] /= norm

    return mat, idf, token_sets


@lru_cache(maxsize=8192)
def _with_parts(tokens: frozenset[str]) -> frozenset[str]:
    parts = {_normalize_single_token(p) for t in tokens if "-" in t for p in t.split("-")}
    return tokens | (parts - {""})


@lru_cache(maxsize=8192)
def _specific_compound_stems(tokens: frozenset[str]) -> frozenset[str]:
    """Specific technical stems from hyphenated compounds (`cowos`, `hbm4`, `solid`, `chiplet`).

    Skips ordinary English modifiers (`state`, `error`, `type`, `self`, etc.) and 2-part
    `<name>-<version>` tokens (`llama-2`, `llama-4`, `gpt-2`, `gpt-6`) so distinct major
    generations do not cross-link on their base name alone.
    """
    stems: set[str] = set()
    for tok in tokens:
        if "-" not in tok:
            continue
        raw_parts = tok.split("-")
        # Avoid linking distinct numbered major versions like `llama-2` and `llama-4`.
        if len(raw_parts) == 2 and raw_parts[1].replace(".", "").isdigit():
            continue
        for part in raw_parts:
            sub = _normalize_single_token(part)
            if len(sub) >= 4 and sub not in _GENERIC_COMPOUND_STEMS:
                stems.add(sub)
    return frozenset(stems)


def find_shared_terms(tokens_a: set[str] | frozenset[str], tokens_b: set[str] | frozenset[str]) -> set[str]:
    """Terms both texts use.

    - Whole words match whole words and compound parts (`CoWoS-L` ~ `CoWoS`).
    - Two distinct compounds match on a shared specific technical stem (`CoWoS-L` ~ `CoWoS-S` via
      `cowos`, `HBM4-based` ~ `HBM4-class` via `hbm4`, `solid-state` ~ `all-solid-state` via `solid`),
      but never on ordinary words (`state-of-the-art` vs `state-space`, `error-prone` vs `error-corrected`)
      or distinct versioned releases (`GPT-2` vs `GPT-6`, `Llama-2` vs `Llama-4`).
    - An identical compound present in both texts counts once (never double-counted with its stem).
    """
    fa = frozenset(tokens_a)
    fb = frozenset(tokens_b)
    shared = (fa & _with_parts(fb)) | (_with_parts(fa) & fb)
    stems = _specific_compound_stems(fa) & _specific_compound_stems(fb)
    if stems:
        stems -= {part for tok in shared if "-" in tok for part in tok.split("-")}
    return set(shared | stems)


def weighted_lexical_overlap(
    tokens_a: set[str] | frozenset[str],
    tokens_b: set[str] | frozenset[str],
    idf: dict[str, float],
) -> tuple[float, list[str]]:
    """Compute IDF-weighted overlap coefficient (shared / min(A, B)) and top shared terms.

    Uses the Szymkiewicz-Simpson overlap coefficient rather than Jaccard so asymmetric
    document lengths (e.g. a concise HN headline vs. a multi-field DB record) do not
    artificially crush lexical overlap scores.
    """
    if not tokens_a or not tokens_b:
        return 0.0, []
    shared = find_shared_terms(tokens_a, tokens_b)
    if not shared:
        return 0.0, []
    w_a = sum(idf.get(t, 1.0) for t in tokens_a)
    w_b = sum(idf.get(t, 1.0) for t in tokens_b)
    denom = min(w_a, w_b)
    shared_w = sum(idf.get(t, 1.0) for t in shared)
    score = min(1.0, shared_w / denom) if denom > 0 else 0.0
    top_shared = sorted(shared, key=lambda t: idf.get(t, 1.0), reverse=True)[:10]
    return float(score), top_shared


def _l2_normalize_vector(values: list[float]) -> list[float]:
    vec = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec.tolist()


class EmbeddingEngine:
    """Computes real dense embeddings via OpenRouter (cached in SQLite) with sparse TF-IDF fallback.

    Guarantees single-provider vector-space consistency (no cross-provider cosine drift):
    - Uses OpenRouter (`POST https://openrouter.ai/api/v1/embeddings`, default
      `qwen/qwen3-embedding-8b` at `1536` Matryoshka dimensions) with SQLite caching.
    - Trips an HTTP 401/402/403 circuit breaker on auth/billing errors and transparently
      falls back to sparse corpus TF-IDF when disabled or unavailable.
    """

    def __init__(
        self,
        state_store: StateStore | None = None,
        enable_embeddings: bool | None = None,
        provider: str | None = None,
        openrouter_api_key: str | None = None,
        openrouter_model: str | None = None,
        dimensions: int | None = None,
        session: requests.Session | None = None,
        auth_cooldown_seconds: float | None = None,
        batch_delay_seconds: float | None = None,
    ) -> None:
        self.state_store = state_store
        if enable_embeddings is None:
            enable_embeddings = os.getenv("ENABLE_SEMANTIC_EMBEDDINGS", "true").strip().lower() in (
                "1", "true", "yes", "on"
            )

        raw_primary = (
            provider
            if provider is not None
            else os.getenv("EMBEDDING_PROVIDER", "openrouter")
        )
        self.primary = normalize_embedding_provider(raw_primary) or "none"
        if self.primary not in SUPPORTED_EMBEDDING_PROVIDERS:
            log.warning(
                "Unsupported EMBEDDING_PROVIDER=%r (only 'openrouter' or 'none' supported); defaulting to 'openrouter'.",
                raw_primary,
            )
            self.primary = "openrouter"

        self.openrouter_api_key = (
            openrouter_api_key
            if openrouter_api_key is not None
            else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self.openrouter_model = (
            openrouter_model
            or os.getenv("OPENROUTER_EMBEDDING_MODEL", DEFAULT_OPENROUTER_EMBEDDING_MODEL)
        ).strip() or DEFAULT_OPENROUTER_EMBEDDING_MODEL

        raw_dims = (
            dimensions
            if dimensions is not None
            else int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))
        )
        self.dimensions = max(0, int(raw_dims))
        self.session = session or build_http_session()

        raw_cooldown = (
            auth_cooldown_seconds
            if auth_cooldown_seconds is not None
            else float(os.getenv("LLM_AUTH_COOLDOWN_SECONDS", str(int(DEFAULT_AUTH_COOLDOWN_SECONDS))))
        )
        self.auth_cooldown_seconds = max(0.0, float(raw_cooldown))

        raw_delay = (
            batch_delay_seconds
            if batch_delay_seconds is not None
            else float(os.getenv("EMBEDDING_BATCH_DELAY_SECONDS", "0.0"))
        )
        self.batch_delay_seconds = max(0.0, float(raw_delay))

        self._provider_disabled_until: dict[str, float] = {}
        self._provider_disabled_reason: dict[str, str] = {}
        self._warned_missing_key: set[str] = set()
        self._enable_flag = bool(enable_embeddings)
        self.enabled = bool(self._enable_flag and self.available_providers())

    def provider_chain(self) -> list[str]:
        if not self._enable_flag or self.primary == "none":
            return []
        return [self.primary]

    def _has_api_key(self, provider: str) -> bool:
        if provider == "openrouter":
            return bool(self.openrouter_api_key)
        return False

    def _trip_provider(self, provider: str, status_code: int, detail: str) -> None:
        self._provider_disabled_until[provider] = time.monotonic() + self.auth_cooldown_seconds
        self._provider_disabled_reason[provider] = f"HTTP {status_code}"
        safe_detail = redact_secrets(
            detail,
            extra_secrets=(self.openrouter_api_key,),
        )
        log.error(
            "OpenRouter embeddings HTTP %s (auth/billing failure): %s — disabling %s embeddings for %ds.",
            status_code,
            safe_detail,
            provider,
            int(self.auth_cooldown_seconds),
        )

    def _is_provider_disabled(self, provider: str) -> bool:
        until = self._provider_disabled_until.get(provider)
        if until is None:
            return False
        if time.monotonic() >= until:
            self._provider_disabled_until.pop(provider, None)
            self._provider_disabled_reason.pop(provider, None)
            log.info("Auth cooldown expired for %s embeddings; re-enabling provider.", provider)
            return False
        return True

    def available_providers(self) -> list[str]:
        """Return configured embedding providers with credentials that are not tripped."""
        avail: list[str] = []
        for prov in self.provider_chain():
            if not self._has_api_key(prov):
                if prov not in self._warned_missing_key:
                    self._warned_missing_key.add(prov)
                    log.warning("Missing OPENROUTER_API_KEY; skipping openrouter embeddings.")
                continue
            if self._is_provider_disabled(prov):
                continue
            avail.append(prov)
        return avail

    def active_label(self) -> str:
        chain = self.provider_chain()
        if not chain:
            return "tfidf_bm25 (embeddings disabled)"
        base = f"OpenRouter ({self.openrouter_model})"
        if not self._has_api_key("openrouter"):
            return f"{base} [no key]"
        if self._is_provider_disabled("openrouter"):
            reason = self._provider_disabled_reason.get("openrouter", "auth error")
            return f"{base} [disabled: {reason}]"
        return base

    def _fetch_openrouter_batch(self, texts: list[str]) -> list[list[float]] | None:
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        sanitized_inputs = [((t or "")[:4000].strip() or "N/A") for t in texts]
        payload: dict = {
            "model": self.openrouter_model,
            "input": sanitized_inputs,
        }
        if self.dimensions > 0:
            payload["dimensions"] = self.dimensions

        try:
            resp = self.session.post(
                OPENROUTER_EMBEDDINGS_URL,
                headers=headers,
                json=payload,
                timeout=45,
            )
            # Fixed-dimension models (e.g. baai/bge-m3) may reject custom `dimensions` with HTTP 400
            if resp.status_code == 400 and "dimensions" in payload:
                log.info(
                    "OpenRouter model %s rejected custom dimensions=%d (HTTP 400); retrying with model default.",
                    self.openrouter_model,
                    self.dimensions,
                )
                retry_payload = {k: v for k, v in payload.items() if k != "dimensions"}
                resp = self.session.post(
                    OPENROUTER_EMBEDDINGS_URL,
                    headers=headers,
                    json=retry_payload,
                    timeout=45,
                )

            if resp.status_code != 200:
                if resp.status_code in AUTH_FAILURE_STATUS_CODES:
                    self._trip_provider("openrouter", resp.status_code, resp.text[:240])
                else:
                    log.warning(
                        "OpenRouter embeddings HTTP %s: %s",
                        resp.status_code,
                        redact_secrets(resp.text[:240], extra_secrets=(self.openrouter_api_key,)),
                    )
                return None

            data = resp.json().get("data") or []
            if len(data) != len(texts):
                log.warning(
                    "OpenRouter embeddings count mismatch: expected %d, got %d",
                    len(texts),
                    len(data),
                )
                return None

            ordered = sorted(
                enumerate(data),
                key=lambda pair: int(pair[1].get("index", pair[0])),
            )
            vecs = [_l2_normalize_vector(item.get("embedding") or []) for _, item in ordered]
            dims = {len(v) for v in vecs}
            if not vecs or 0 in dims or len(dims) != 1:
                log.warning("OpenRouter embeddings returned empty or ragged vector dimensions: %s", dims)
                return None
            return vecs
        except Exception as exc:
            log.warning(
                "OpenRouter embeddings failed: %s",
                redact_secrets(exc, extra_secrets=(self.openrouter_api_key,)),
            )
            return None

    def _cache_input(self, text: str) -> str:
        return (text or "")[:4000].strip() or "N/A"

    def _cache_keys(self, texts: list[str]) -> list[str]:
        return [
            StateStore.make_embedding_cache_key(self.openrouter_model, self.dimensions, self._cache_input(t))
            for t in texts
        ]

    def stored_vectors(self, texts: list[str]) -> list[np.ndarray | None]:
        """Vectors that earlier runs saved, `None` where there is none. Never calls the API."""
        if self.state_store is None or not self._enable_flag:
            return [None] * len(texts)
        keys = self._cache_keys(texts)
        out: list[np.ndarray | None] = []
        for start in range(0, len(keys), 500):  # small chunks: parsed JSON floats take 8x the memory of float32
            chunk = keys[start : start + 500]
            cached = self.state_store.get_cached_embeddings(chunk)
            out.extend(np.asarray(cached[k], dtype=np.float32) if k in cached else None for k in chunk)
        return out

    def _embed_with_openrouter(
        self,
        texts: list[str],
    ) -> tuple[np.ndarray | None, str]:
        model_id = self.openrouter_model
        normalized_texts = [self._cache_input(t) for t in texts]
        keys = self._cache_keys(texts)
        cached = self.state_store.get_cached_embeddings(keys) if self.state_store else {}

        # Deduplicate missing keys within the same call so repeated texts are fetched only once
        missing_by_key: dict[str, str] = {}
        for k, t in zip(keys, normalized_texts):
            if k not in cached and k not in missing_by_key:
                missing_by_key[k] = t

        missing_keys = list(missing_by_key.keys())
        newly_computed: dict[str, list[float]] = {}

        batch_size = 64
        for start in range(0, len(missing_keys), batch_size):
            if start > 0 and self.batch_delay_seconds > 0.0:
                time.sleep(self.batch_delay_seconds)
            key_chunk = missing_keys[start : start + batch_size]
            text_chunk = [missing_by_key[k] for k in key_chunk]
            vecs = self._fetch_openrouter_batch(text_chunk)
            if vecs is None:
                return None, model_id
            for k, vec in zip(key_chunk, vecs):
                cached[k] = vec
                newly_computed[k] = vec

        if newly_computed and self.state_store:
            self.state_store.save_cached_embeddings(model_id, newly_computed)

        rows = [cached[k] for k in keys]
        dims = {len(r) for r in rows}
        if not rows or 0 in dims or len(dims) != 1:
            return None, model_id
        matrix = np.asarray(rows, dtype=np.float32)
        return matrix, model_id

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray | None, str]:
        """Return (L2-normalized embedding matrix, backend_name) or (None, 'tfidf_bm25')."""
        if not texts or not self._enable_flag:
            return None, "tfidf_bm25"

        if not self.available_providers():
            return None, "tfidf_bm25"

        matrix, model_id = self._embed_with_openrouter(texts)
        if matrix is not None:
            return matrix, model_id

        log.warning("OpenRouter embeddings failed; falling back to sparse TF-IDF.")
        return None, "tfidf_bm25"
