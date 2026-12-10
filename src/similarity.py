"""Real similarity engine: Dual-provider embeddings (Gemini + OpenRouter, cached in SQLite) + sparse corpus TF-IDF.

Never masquerades character n-gram heuristics as dense neural embeddings:
every similarity computation explicitly declares whether it used a dense
embedding model (e.g. `gemini-embedding-001` or `openai/text-embedding-3-small`)
or `tfidf_bm25`.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from collections import Counter

import numpy as np
import requests

from src.http_client import build_http_session
from src.security_utils import redact_secrets, validate_gemini_model_id
from src.state_store import StateStore

log = logging.getLogger(__name__)

SUPPORTED_EMBEDDING_PROVIDERS = {"gemini", "openrouter", "none"}
AUTH_FAILURE_STATUS_CODES = frozenset({401, 402, 403})
DEFAULT_AUTH_COOLDOWN_SECONDS = 3600.0
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"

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


def normalize_embedding_provider(name: str | None) -> str:
    val = (name or "").strip().lower()
    if val in {"google", "gemini-official", "google-gemini"}:
        return "gemini"
    return val


def tokenize_technical(text: str) -> list[str]:
    """Tokenize technical prose while preserving domain identifiers (hbm4, 2nm, cowos-l, fp4, c++)."""
    raw_tokens = TOKEN_RE.findall((text or "").lower())
    cleaned: list[str] = []
    for tok in raw_tokens:
        t = tok.strip(".-+/")
        if len(t) < 2 or t in STOPWORDS or t.isdigit():
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is", "os", "ics")):
            t = t[:-1]
        cleaned.append(t)
    return cleaned


def compute_tfidf_sparse(
    texts: list[str],
) -> tuple[list[dict[str, float]], dict[str, float], list[set[str]]]:
    """Build L2-normalized sparse corpus TF-IDF vectors (`dict[token, weight]`) and IDF dict.

    Avoids allocating a dense `(n_docs, vocab_size)` float32 NumPy array, which can exceed
    250-350 MB on multi-thousand-item DB corpora and trigger OOM kills on 1 GB droplets.
    """
    docs_tokens = [tokenize_technical(t) for t in texts]
    token_sets = [set(toks) for toks in docs_tokens]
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


def compute_tfidf_matrix(texts: list[str]) -> tuple[np.ndarray, dict[str, float], list[set[str]]]:
    """Build real L2-normalized dense corpus TF-IDF vectors and IDF dictionary."""
    docs_tokens = [tokenize_technical(t) for t in texts]
    token_sets = [set(toks) for toks in docs_tokens]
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


def weighted_lexical_overlap(
    tokens_a: set[str],
    tokens_b: set[str],
    idf: dict[str, float],
) -> tuple[float, list[str]]:
    """Compute IDF-weighted overlap coefficient (shared / min(A, B)) and top shared terms.

    Uses the Szymkiewicz-Simpson overlap coefficient rather than Jaccard so asymmetric
    document lengths (e.g. a concise HN headline vs. a multi-field DB record) do not
    artificially crush lexical overlap scores.
    """
    if not tokens_a or not tokens_b:
        return 0.0, []
    shared = tokens_a & tokens_b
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
    """Computes real dense embeddings via Gemini and/or OpenRouter (cached in SQLite) with TF-IDF fallback.

    Supports:
    - Primary + optional automatic failover provider (`EMBEDDING_PROVIDER` / `EMBEDDING_FALLBACK_PROVIDER`)
      across `gemini` (free tier via official `batchEmbedContents`) and `openrouter`
      (`POST https://openrouter.ai/api/v1/embeddings`).
    - Vector-space purity: every call to `embed_texts()` returns vectors strictly from one
      model so embeddings from different providers are never mixed in the same dot product.
    - Independent per-provider HTTP 401/402/403 circuit breakers and optional inter-batch delay
      to stay comfortably within Gemini free-tier RPM limits.
    """

    def __init__(
        self,
        state_store: StateStore | None = None,
        enable_embeddings: bool | None = None,
        provider: str | None = None,
        fallback_provider: str | None = None,
        gemini_api_key: str | None = None,
        model_name: str | None = None,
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
            else os.getenv("EMBEDDING_PROVIDER", "gemini")
        )
        raw_fallback = (
            fallback_provider
            if fallback_provider is not None
            else os.getenv("EMBEDDING_FALLBACK_PROVIDER", "")
        )
        self.primary = normalize_embedding_provider(raw_primary) or "none"
        if self.primary not in SUPPORTED_EMBEDDING_PROVIDERS:
            log.warning("Unsupported EMBEDDING_PROVIDER=%r; defaulting to 'gemini'.", raw_primary)
            self.primary = "gemini"

        self.fallback = normalize_embedding_provider(raw_fallback)
        if self.fallback and (
            self.fallback not in {"gemini", "openrouter"} or self.fallback == self.primary
        ):
            self.fallback = ""

        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.model_name = validate_gemini_model_id(
            model_name or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL),
            default=DEFAULT_GEMINI_EMBEDDING_MODEL,
        )

        self.openrouter_api_key = (
            openrouter_api_key
            if openrouter_api_key is not None
            else os.getenv("OPENROUTER_API_KEY", "")
        ).strip()
        self.openrouter_model = (
            openrouter_model
            or os.getenv("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")
        ).strip()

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
        chain = [self.primary]
        if self.fallback:
            chain.append(self.fallback)
        return chain

    def _has_api_key(self, provider: str) -> bool:
        if provider == "gemini":
            return bool(self.gemini_api_key)
        if provider == "openrouter":
            return bool(self.openrouter_api_key)
        return False

    def _model_for_provider(self, provider: str) -> str:
        return self.model_name if provider == "gemini" else self.openrouter_model

    def _trip_provider(self, provider: str, status_code: int, detail: str) -> None:
        self._provider_disabled_until[provider] = time.monotonic() + self.auth_cooldown_seconds
        self._provider_disabled_reason[provider] = f"HTTP {status_code}"
        title = "Gemini" if provider == "gemini" else "OpenRouter"
        safe_detail = redact_secrets(
            detail,
            extra_secrets=(self.gemini_api_key, self.openrouter_api_key),
        )
        log.error(
            "%s embeddings HTTP %s (auth/billing failure): %s — disabling %s embeddings for %ds.",
            title,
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
                    env_name = "GEMINI_API_KEY" if prov == "gemini" else "OPENROUTER_API_KEY"
                    log.warning("Missing %s; skipping %s embeddings.", env_name, prov)
                continue
            if self._is_provider_disabled(prov):
                continue
            avail.append(prov)
        return avail

    def active_label(self) -> str:
        chain = self.provider_chain()
        if not chain:
            return "tfidf_bm25 (embeddings disabled)"
        labels: list[str] = []
        for p in chain:
            base = (
                f"Gemini ({self.model_name})"
                if p == "gemini"
                else f"OpenRouter ({self.openrouter_model})"
            )
            if not self._has_api_key(p):
                base = f"{base} [no key]"
            elif self._is_provider_disabled(p):
                reason = self._provider_disabled_reason.get(p, "auth error")
                base = f"{base} [disabled: {reason}]"
            labels.append(base)
        return " -> fallback ".join(labels)

    def _fetch_gemini_batch(self, texts: list[str]) -> list[list[float]] | None:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:batchEmbedContents"
        headers = {
            "x-goog-api-key": self.gemini_api_key,
            "Content-Type": "application/json",
        }
        req_items = []
        for text in texts:
            item: dict = {
                "model": f"models/{self.model_name}",
                "content": {"parts": [{"text": text[:4000]}]},
            }
            if self.dimensions > 0:
                item["outputDimensionality"] = self.dimensions
            if self.model_name == "gemini-embedding-001":
                item["taskType"] = "SEMANTIC_SIMILARITY"
            req_items.append(item)

        try:
            resp = self.session.post(
                url,
                headers=headers,
                json={"requests": req_items},
                timeout=45,
            )
            if resp.status_code != 200:
                if resp.status_code in AUTH_FAILURE_STATUS_CODES:
                    self._trip_provider("gemini", resp.status_code, resp.text[:240])
                else:
                    log.warning(
                        "Gemini batchEmbedContents HTTP %s: %s",
                        resp.status_code,
                        redact_secrets(resp.text[:240], extra_secrets=(self.gemini_api_key,)),
                    )
                return None

            embeddings = resp.json().get("embeddings") or []
            if len(embeddings) != len(texts):
                log.warning(
                    "Gemini batchEmbedContents count mismatch: expected %d, got %d",
                    len(texts),
                    len(embeddings),
                )
                return None

            return [_l2_normalize_vector(emb.get("values") or []) for emb in embeddings]
        except Exception as exc:
            log.warning(
                "Gemini batchEmbedContents failed: %s",
                redact_secrets(exc, extra_secrets=(self.gemini_api_key,)),
            )
            return None

    def _fetch_openrouter_batch(self, texts: list[str]) -> list[list[float]] | None:
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        payload: dict = {
            "model": self.openrouter_model,
            "input": [t[:4000] for t in texts],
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
            return [_l2_normalize_vector(item.get("embedding") or []) for _, item in ordered]
        except Exception as exc:
            log.warning(
                "OpenRouter embeddings failed: %s",
                redact_secrets(exc, extra_secrets=(self.openrouter_api_key,)),
            )
            return None

    def _embed_with_provider(
        self,
        provider: str,
        texts: list[str],
    ) -> tuple[np.ndarray | None, str]:
        model_id = self._model_for_provider(provider)
        keys = [
            StateStore.make_embedding_cache_key(model_id, self.dimensions, t[:4000])
            for t in texts
        ]
        cached = self.state_store.get_cached_embeddings(keys) if self.state_store else {}

        # Deduplicate missing keys within the same call so repeated texts are fetched only once
        missing_by_key: dict[str, str] = {}
        for k, t in zip(keys, texts):
            if k not in cached and k not in missing_by_key:
                missing_by_key[k] = t

        missing_keys = list(missing_by_key.keys())
        newly_computed: dict[str, list[float]] = {}

        # Gemini batchEmbedContents supports up to 100 inputs per HTTP call (halves free-tier RPM)
        batch_size = 100 if provider == "gemini" else 64
        for start in range(0, len(missing_keys), batch_size):
            if start > 0 and self.batch_delay_seconds > 0.0:
                time.sleep(self.batch_delay_seconds)
            key_chunk = missing_keys[start : start + batch_size]
            text_chunk = [missing_by_key[k] for k in key_chunk]
            vecs = (
                self._fetch_gemini_batch(text_chunk)
                if provider == "gemini"
                else self._fetch_openrouter_batch(text_chunk)
            )
            if vecs is None:
                return None, model_id
            for k, vec in zip(key_chunk, vecs):
                cached[k] = vec
                newly_computed[k] = vec

        if newly_computed and self.state_store:
            self.state_store.save_cached_embeddings(model_id, newly_computed)

        matrix = np.asarray([cached[k] for k in keys], dtype=np.float32)
        return matrix, model_id

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray | None, str]:
        """Return (L2-normalized embedding matrix, backend_name) or (None, 'tfidf_bm25')."""
        if not texts or not self._enable_flag:
            return None, "tfidf_bm25"

        providers = self.available_providers()
        if not providers:
            return None, "tfidf_bm25"

        for idx, prov in enumerate(providers):
            if idx > 0:
                log.warning("Primary embedding provider failed; failing over to %s.", prov)
            matrix, model_id = self._embed_with_provider(prov, texts)
            if matrix is not None:
                return matrix, model_id

        log.warning("All configured embedding providers failed; falling back to sparse TF-IDF.")
        return None, "tfidf_bm25"
