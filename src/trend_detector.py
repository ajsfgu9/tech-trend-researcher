"""External trend detection using dependence-discounted Empirical-Bayes Noisy-OR confidence,
3-layer causal propagation scoring (L1 Artifact -> L2 Builder/Social -> L3 Media/Market Consensus),
historically anchored platform-normalized velocity, true signed acceleration over >=30m windows,
exact artifact linking (canonical URL / arXiv ID), and Average-Linkage Agglomerative Clustering (UPGMA).

Key guarantees:
- Operates STRICTLY on external signals (never on upstream bot DB rows).
- Computes real age-normalized engagement rates, mid-rank tie-fair within-platform percentiles,
  14-day historically anchored velocity intensity (so platform-wide surges/slumps move `trend_score`
  while keeping cross-platform fairness), and true signed acceleration (`recent_rate - prev_rate`)
  strictly over `>= 30 min` snapshot windows so 4–10 minute scans never suffer short-interval noise.
- Collapses same-platform duplicate artifacts/titles before computing platform sample
  sizes, medians, and Empirical-Bayes priors so reposts cannot skew platform baselines.
- Links external signals that reference the exact same canonical URL or arXiv paper ID
  (across `arxiv.org` and `huggingface.co/papers`, and case-insensitively on `github.com`
  / `huggingface.co`) at similarity `1.0` before UPGMA clustering so cross-platform
  corroboration is never missed due to paraphrased titles.
- Isolates distinct `hf_trending_models` and `hf_trending_spaces` repositories structurally so
  unrelated open-weight releases or demo Spaces never collapse into a single mega-cluster
  with unrelated repos/papers while repackaged/resized variants of one release still merge cleanly.
- Applies dependence-discounted Empirical-Bayes Noisy-OR evidence confidence:
      C = 1 - prod((1 - c_i) ** w_i),   N_eff = sum(w_i),
      P_eff = sum_p max_{i in p} w_i,   L_eff = sum_L max_{i in L} w_i
- Rewards forward causal cross-layer propagation (`L1` -> `L2` -> `L3` within a 2h simultaneous-launch
  cushion) at full `1.0x`, while discounting reverse-order cross-layer reactions (`0.4x`).
- Computes z-scores ONLY when `StateStore` has >= 10 real historical snapshots
  for that platform (read BEFORE storing current-run snapshots).
- Clusters related signals via order-independent Average-Linkage Agglomerative
  Clustering (UPGMA) with a minimum pairwise cohesion guard (`min_link_threshold`).
- Attaches L2-normalized cluster centroids from Call #1 dense embeddings so Track 2A
  can reuse them directly without re-embedding external clusters.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta, timezone
from urllib.parse import urlsplit

import numpy as np

from src.external_collectors import canonicalize_url
from src.models import ExternalSignal, ExternalTrendCluster, get_platform_causal_layer
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    tokenize_technical,
)
from src.state_store import StateStore

_SMALL_PLATFORM_ENGAGEMENT_PRIOR = 25.0
MIN_ACCEL_WINDOW_HOURS = 0.5   # >= 30 minutes between baseline and current snapshot (eliminates 4-10m Poisson noise)
MAX_ACCEL_WINDOW_HOURS = 24.0
CAUSAL_ORDER_GRACE_HOURS = 2.0  # Simultaneous launches / minor README edits within 2h still count as forward causal
_LAYER_RANK: dict[str, int] = {"L1": 1, "L2": 2, "L3": 3}

_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)|huggingface\.co/papers)/(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_ARXIV_TAG_RE = re.compile(r"\barxiv:(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
_HN_PREFIX_RE = re.compile(r"^(?:show|ask|tell)\s+hn\s*[:\-–—]?\s*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_INDEX_SUFFIX_RE = re.compile(r"/index\.(?:html?|php)$", re.IGNORECASE)

# Multi-tenant platforms where distinct items/papers/markets are NOT from the same editorial publisher
_MULTI_TENANT_HOSTS = frozenset(
    {
        "arxiv.org",
        "biorxiv.org",
        "medrxiv.org",
        "huggingface.co",
        "news.ycombinator.com",
        "lobste.rs",
        "reddit.com",
        "old.reddit.com",
        "bsky.app",
        "bsky.social",
        "x.com",
        "twitter.com",
        "medium.com",
        "substack.com",
        "youtube.com",
        "youtu.be",
        "techmeme.com",
        "hachyderm.io",
        "sigmoid.social",
        "fosstodon.org",
        "mastodon.social",
        "finance.yahoo.com",
        "polymarket.com",
    }
)

_EVENT_SHOCK_PLATFORMS = frozenset({"market_anomaly", "polymarket"})
# Their score says how strong something is right now (trending score, 24h move, links in a cluster). It does not
# count votes since publication, so an unchanged score means steady, not fading.
_LEVEL_SCORE_PLATFORMS = _EVENT_SHOCK_PLATFORMS | {"hf_trending_models", "hf_trending_spaces", "techmeme"}
_CASE_INSENSITIVE_PATH_HOSTS = frozenset({"github.com", "huggingface.co"})
_L1_ARTIFACT_PLATFORMS = frozenset(
    {"hf_trending_models", "hf_trending_spaces", "hf_daily_papers", "github", "github_releases"}
)
_GENERIC_L1_NAME_TOKENS = frozenset(
    {
        "model", "models", "space", "spaces", "demo", "chat", "open", "free", "fast",
        "tiny", "mini", "base", "large", "small", "flash", "pro", "omni", "local",
        "llm", "ai", "ml", "image", "video", "audio", "speech", "text", "code",
        "agent", "agents", "eval", "evals", "bench", "benchmark", "train", "training",
        "lora", "gguf", "fp8", "fp4", "int4", "v1", "v2", "v3", "v4",
    }
)


def _parse_iso(ts: str) -> datetime:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def _try_parse_iso(ts: str | None) -> datetime | None:
    raw = (ts or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _median(values: list[float]) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def _extract_host(url: str) -> str:
    return urlsplit((url or "").strip()).netloc.lower().removeprefix("www.")


def _extract_arxiv_id(url: str) -> str:
    m = _ARXIV_ID_RE.search((url or "").strip())
    return m.group(1) if m else ""


def _extract_hf_model_repo_id(url: str) -> str:
    """Return canonical `org/repo` for a Hugging Face model URL, else `""`."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "huggingface.co":
        return ""
    parts = [p for p in (parsed.path or "").split("/") if p]
    if len(parts) < 2:
        return ""
    if parts[0].lower() in {"papers", "spaces", "datasets", "collections", "blog"}:
        return ""
    return f"{parts[0].lower()}/{parts[1].lower()}"


def _extract_hf_space_repo_id(url: str) -> str:
    """Return canonical `org/repo` for a Hugging Face Space URL, else `""`."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "huggingface.co":
        return ""
    parts = [p for p in (parsed.path or "").split("/") if p]
    if len(parts) >= 3 and parts[0].lower() == "spaces":
        return f"{parts[1].lower()}/{parts[2].lower()}"
    return ""


def _extract_signal_arxiv_ids(sig: ExternalSignal) -> set[str]:
    """Return any arXiv IDs referenced by a signal's URL, tags, or summary."""
    ids: set[str] = set()
    url_aid = _extract_arxiv_id(sig.url)
    if url_aid:
        ids.add(url_aid)
    for tag in sig.tags or []:
        for m in _ARXIV_TAG_RE.findall(str(tag)):
            ids.add(m)
    for m in _ARXIV_TAG_RE.findall(sig.summary or ""):
        ids.add(m)
    return ids


# Packaging and tuning suffixes that do not make a new model
_HF_VARIANT_TOKENS = frozenset(
    {
        "instruct", "chat", "base", "it", "hf", "gguf", "mlx", "awq", "gptq", "exl2", "exl3",
        "bnb", "dynamic", "i1", "quantized", "fp8", "fp16", "bf16", "int4", "int8", "nvfp4",
        "4bit", "8bit",
    }
)
_HF_SIZE_TOKEN_RE = re.compile(r"a?\d+(?:\.\d+)?[bme]")
_SHORT_VERSIONED_TOKEN_RE = re.compile(r"^([a-z]{2,})(\d+(?:\.\d+)*)$")


def _is_same_hf_release(sig_a: ExternalSignal, sig_b: ExternalSignal) -> bool:
    """`unsloth/Qwen4-32B-Instruct-GGUF` repackages `Qwen/Qwen4-32B`, and `Qwen/Qwen4-8B` is another size of it.

    Across publishers the name must carry a version number (`qwen4`), or match in full: `voice-1b` and `voice-7b`
    may have nothing in common. Other models of one publisher count only when they cite the same paper and share
    the leading name. The paper alone proves nothing: default model cards and benchmark lists cite the same ones.
    """
    org_a, _, name_a = _extract_hf_model_repo_id(sig_a.url).partition("/")
    org_b, _, name_b = _extract_hf_model_repo_id(sig_b.url).partition("/")
    if not name_a or not name_b:
        return False
    parts_a, parts_b = (
        [t for t in re.split(r"[-_]", name) if t and t not in _HF_VARIANT_TOKENS] for name in (name_a, name_b)
    )
    if parts_a and parts_a == parts_b:
        return True
    model_a, model_b = ([t for t in parts if not _HF_SIZE_TOKEN_RE.fullmatch(t)] for parts in (parts_a, parts_b))
    if model_a == model_b and (org_a == org_b or re.search(r"\d", "".join(model_a))):
        return True
    if org_a != org_b:
        return False
    leading = [re.split(r"[^a-z]", name, maxsplit=1)[0] for name in (name_a, name_b)]
    shared_papers = _extract_signal_arxiv_ids(sig_a) & _extract_signal_arxiv_ids(sig_b)
    return bool(shared_papers) and leading[0] == leading[1]


def _shares_distinctive_repo_token(repo_id: str, other: ExternalSignal) -> bool:
    """Check whether a repo's distinctive project/model name appears in another signal's text.

    Handles both multi-character project names (`qwen4`, `deepseek`, `mistral`) and short
    versioned model families (`GLM-5.4` / `GLM 5.4`, `Phi-4` / `Phi 4`, `Yi-1.5` / `Yi 1.5`)
    without matching unrelated generic words (`phi` alone, `model`, `image`, `flash`).
    """
    _org, _, repo_name = (repo_id or "").partition("/")
    if not repo_name:
        return False
    haystack = f"{other.title} {other.summary} {other.url}".lower()
    if repo_name in haystack:
        return True

    # Preserve dotted version numbers (`5.4`, `1.5`, `4.1`) while splitting repo separators
    raw_parts = [p for p in re.split(r"[-_/]+", repo_name) if p]
    core_parts = [
        p
        for p in raw_parts
        if p not in _HF_VARIANT_TOKENS and not _HF_SIZE_TOKEN_RE.fullmatch(p)
    ]

    # 1. Adjacent short-name + version pair (e.g. `glm` + `5.4`, `phi` + `4`, `yi` + `1.5`)
    for first, second in zip(core_parts, core_parts[1:]):
        if (
            len(first) >= 2
            and first.isalpha()
            and first not in _GENERIC_L1_NAME_TOKENS
            and re.match(r"^\d+(?:\.\d+)*$", second)
        ):
            if re.search(
                rf"(?<![a-z0-9]){re.escape(first)}[-_\s.]?{re.escape(second)}(?![a-z0-9])",
                haystack,
            ):
                return True

    # 2. Compact alpha+version tokens (`qwen4`, `hy4.1`, `wan22`) and >=4-char distinctive names
    for tok in core_parts:
        if tok in _GENERIC_L1_NAME_TOKENS:
            continue
        m_ver = _SHORT_VERSIONED_TOKEN_RE.fullmatch(tok)
        if m_ver:
            alpha, ver = m_ver.group(1), m_ver.group(2)
            if alpha not in _GENERIC_L1_NAME_TOKENS:
                if re.search(
                    rf"(?<![a-z0-9]){re.escape(alpha)}[-_\s.]?{re.escape(ver)}(?![a-z0-9])",
                    haystack,
                ):
                    return True
            continue
        for sub in tok.split("."):
            if (
                len(sub) >= 4
                and sub not in _HF_VARIANT_TOKENS
                and sub not in _GENERIC_L1_NAME_TOKENS
                and not _HF_SIZE_TOKEN_RE.fullmatch(sub)
            ):
                if re.search(rf"(?<![a-z0-9]){re.escape(sub)}(?![a-z0-9])", haystack):
                    return True
    return False


def _artifact_key(url: str) -> str:
    """Canonical underlying artifact key collapsing arXiv URL variants, http/https/www mirrors,
    trailing `/index.html` pages, and case variants on GitHub/Hugging Face paths."""
    aid = _extract_arxiv_id(url)
    if aid:
        return f"arxiv:{aid}"
    canon = canonicalize_url(url)
    if not canon:
        return ""
    parsed = urlsplit(canon)
    host = parsed.netloc.lower().removeprefix("www.")
    if not host:
        return ""
    raw_path = _INDEX_SUFFIX_RE.sub("", parsed.path or "")
    path = raw_path.rstrip("/") or "/"
    if host in _CASE_INSENSITIVE_PATH_HOSTS:
        path = path.lower()
    query = f"?{parsed.query}" if parsed.query else ""
    return f"url:{host}{path}{query}"


def _normalize_title_key(title: str) -> str:
    """Normalized headline key for duplicate / syndicated article detection."""
    stripped = _HN_PREFIX_RE.sub("", (title or "").strip().lower())
    norm = _NON_ALNUM_RE.sub(" ", stripped).strip()
    return norm if len(norm) >= 15 else ""


def _publisher_origin_key(url: str) -> str:
    """Editorial publisher origin key (treats multi-tenant hosts as non-shared; scopes GitHub to owner)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    host = parsed.netloc.lower().removeprefix("www.")
    if not host or host in _MULTI_TENANT_HOSTS:
        return ""
    if host == "github.com":
        parts = [p for p in parsed.path.split("/") if p]
        return f"github.com/{parts[0].lower()}" if parts else ""
    return host


def _classify_propagation_stage(layers: list[str]) -> str:
    """Classify a cluster's lifecycle stage from its active causal layers (`L1`/`L2`/`L3`)."""
    lset = set(layers)
    if len(lset) >= 3:
        return "full_propagation"
    if "L1" in lset and "L3" in lset:
        return "direct_media_wave"
    if "L1" in lset and "L2" in lset:
        return "builder_wave"
    if "L2" in lset and "L3" in lset:
        return "narrative_wave"
    if "L1" in lset:
        return "artifact_spark"
    if "L3" in lset:
        return "media_consensus"
    return "builder_debate"


def _causal_layer_order_factor(member_sigs: list[ExternalSignal]) -> float:
    """Check whether multi-layer clusters actually propagated forward (`L1 -> L2 -> L3`).

    - Forward or simultaneous transitions (`earliest(lower_layer) <= earliest(higher_layer) + 2h`,
      which also tolerates minor README/`lastModified` bumps) earn full `1.0` credit.
    - Clearly reverse-order transitions (downstream media/social broke >2h *before* an upstream
      artifact/builder reaction) are discounted to `0.4` so forward causal waves strictly outrank
      reverse reactions without zeroing genuine multi-layer stories.
    - A stamp of exactly midnight only names the day (Mastodon cards without a time), so it is no proof
      that the higher layer came first on that day.
    """
    layer_earliest: dict[str, datetime] = {}
    layer_latest_start: dict[str, datetime] = {}
    for sig in member_sigs:
        layer = get_platform_causal_layer(sig.platform)
        dt = _try_parse_iso(sig.published_at_utc)
        if dt is None:
            continue
        day_only = dt.astimezone(timezone.utc).time() == time.min
        latest = dt + timedelta(days=1) if day_only else dt
        layer_earliest[layer] = min(dt, layer_earliest.get(layer, dt))
        layer_latest_start[layer] = min(latest, layer_latest_start.get(layer, latest))

    ordered_layers = sorted(layer_earliest.keys(), key=lambda lyr: _LAYER_RANK.get(lyr, 99))
    if len(ordered_layers) < 2:
        return 1.0

    grace = timedelta(hours=CAUSAL_ORDER_GRACE_HOURS)
    weights: list[float] = []
    for lyr_a, lyr_b in zip(ordered_layers, ordered_layers[1:]):
        if layer_earliest[lyr_a] <= layer_latest_start[lyr_b] + grace:
            weights.append(1.0)
        else:
            weights.append(0.4)
    return sum(weights) / float(len(weights))


def _deduplicate_platform_signals(
    plat_sigs: list[ExternalSignal],
) -> tuple[list[ExternalSignal], dict[str, str]]:
    """Collapse same-platform duplicate artifacts or identical titles to their strongest copy.

    Prevents same-platform duplicates (e.g. arXiv `/abs/` + `/pdf/` or syndicated headlines)
    from inflating `platform_sizes` across the small-platform prior threshold or skewing medians.
    """
    ranked = sorted(
        plat_sigs,
        key=lambda s: (s.engagement_total, s.engagement_rate_per_hour, s.signal_id),
        reverse=True,
    )
    unique: list[ExternalSignal] = []
    rep_by_art: dict[str, str] = {}
    rep_by_title: dict[str, str] = {}
    rep_map: dict[str, str] = {}

    for sig in ranked:
        art = _artifact_key(sig.url)
        tkey = _normalize_title_key(sig.title)
        rep_id = (
            rep_by_art.get(art)
            if art and art in rep_by_art
            else (rep_by_title.get(tkey) if tkey and tkey in rep_by_title else None)
        )
        if rep_id is not None:
            rep_map[sig.signal_id] = rep_id
            if art and art not in rep_by_art:
                rep_by_art[art] = rep_id
            if tkey and tkey not in rep_by_title:
                rep_by_title[tkey] = rep_id
            continue

        unique.append(sig)
        rep_map[sig.signal_id] = sig.signal_id
        if art:
            rep_by_art[art] = sig.signal_id
        if tkey:
            rep_by_title[tkey] = sig.signal_id

    return unique, rep_map


def _apply_exact_artifact_links(
    sim_matrix: np.ndarray,
    signals: list[ExternalSignal],
) -> np.ndarray:
    """Link external signals pointing to the exact same canonical URL or arXiv ID at 1.0."""
    by_artifact: dict[str, list[int]] = defaultdict(list)
    for idx, sig in enumerate(signals):
        akey = _artifact_key(sig.url)
        if akey:
            by_artifact[akey].append(idx)
        for aid in _extract_signal_arxiv_ids(sig):
            by_artifact[f"arxiv:{aid}"].append(idx)

    linked = False
    for idxs in by_artifact.values():
        uniq_idxs = list(dict.fromkeys(idxs))
        if len(uniq_idxs) < 2:
            continue
        if not linked:
            # Keep look-alikes below 1.0 so an exact link always merges first, even against an
            # identical embedding. (`np.minimum` also returns a copy.)
            sim_matrix = np.minimum(sim_matrix, 0.999)
            linked = True
        for i in uniq_idxs:
            for j in uniq_idxs:
                if i != j:
                    sim_matrix[i, j] = 1.0
    return sim_matrix


def _apply_hf_model_isolation(
    sim_matrix: np.ndarray,
    signals: list[ExternalSignal],
) -> np.ndarray:
    """Prevent unrelated Hugging Face model/Space repositories from collapsing into mega-clusters.

    1. Distinct `hf_trending_models` repos are isolated from each other unless they belong to
       the same release (`_is_same_hf_release`).
    2. Distinct `hf_trending_spaces` repos are isolated from unrelated L1 artifacts (other Spaces,
       models, GitHub repos, HF Daily Papers) unless they share an exact URL/arXiv link (`>= 0.999`)
       or a distinctive project/model name token.
    3. `hf_trending_models` vs `hf_daily_papers` or GitHub pairs without an exact link (`>= 0.999`) require a
       shared distinctive model-name token so unrelated models cannot hijack a paper or repository cluster.
    """
    n = len(signals)
    if n < 2:
        return sim_matrix

    plats = [(sig.platform or "").strip().lower() for sig in signals]
    model_ids = [_extract_hf_model_repo_id(sig.url) if plats[i] == "hf_trending_models" else "" for i, sig in enumerate(signals)]
    space_ids = [_extract_hf_space_repo_id(sig.url) if plats[i] == "hf_trending_spaces" else "" for i, sig in enumerate(signals)]

    modified = False

    def _zero_pair(i: int, j: int) -> None:
        nonlocal sim_matrix, modified
        if not modified:
            sim_matrix = sim_matrix.copy()
            modified = True
        sim_matrix[i, j] = 0.0
        sim_matrix[j, i] = 0.0

    for i in range(n):
        pi = plats[i]
        if pi not in _L1_ARTIFACT_PLATFORMS:
            continue
        for j in range(i + 1, n):
            pj = plats[j]
            if pj not in _L1_ARTIFACT_PLATFORMS:
                continue
            # 1. Model vs Model: ALWAYS enforce release-level isolation even if embeddings
            # are identical (>= 0.999) or boilerplate model-card arXiv tags triggered an exact link.
            if model_ids[i] and model_ids[j]:
                if not _is_same_hf_release(signals[i], signals[j]):
                    _zero_pair(i, j)
                continue

            if float(sim_matrix[i, j]) >= 0.999:
                continue

            # 2. Space vs any L1 artifact (other Space, Model, GitHub repo, HF Daily Paper)
            if space_ids[i] or space_ids[j]:
                if space_ids[i] and space_ids[j]:
                    if space_ids[i] != space_ids[j]:
                        _zero_pair(i, j)
                    continue
                sp_id = space_ids[i] or space_ids[j]
                other_sig = signals[j] if space_ids[i] else signals[i]
                other_repo = model_ids[j] if space_ids[i] else model_ids[i]
                if not (
                    _shares_distinctive_repo_token(sp_id, other_sig)
                    or (other_repo and _shares_distinctive_repo_token(other_repo, signals[i] if space_ids[i] else signals[j]))
                ):
                    _zero_pair(i, j)
                continue

            # 3. Model vs HF Daily Paper or GitHub repo without an exact link
            if model_ids[i] or model_ids[j]:
                m_id = model_ids[i] or model_ids[j]
                other_sig = signals[j] if model_ids[i] else signals[i]
                if not _shares_distinctive_repo_token(m_id, other_sig):
                    _zero_pair(i, j)

    return sim_matrix


def _compute_cluster_evidence_confidence(
    member_indices: list[int],
    signals: list[ExternalSignal],
    signal_credibility: dict[str, float],
    raw_sim_matrix: np.ndarray,
    is_dense: bool,
) -> tuple[float, float, float, float]:
    """Compute dependence-discounted Noisy-OR confidence C, effective sample size N_eff,
    effective cross-platform count P_eff, and effective causal layer count L_eff."""
    if not member_indices:
        return 0.0, 0.0, 0.0, 0.0

    ordered_indices = sorted(
        member_indices,
        key=lambda i: (
            signal_credibility.get(signals[i].signal_id, 0.5),
            signals[i].engagement_total,
            signals[i].signal_id,
        ),
        reverse=True,
    )

    syndication_sim_thresh = 0.92 if is_dense else 0.82
    counted_indices: list[int] = []
    seen_platform_artifacts: set[tuple[str, str]] = set()
    seen_platform_titles: set[tuple[str, str]] = set()
    artifact_counts: Counter[str] = Counter()
    title_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()
    platform_max_weight: dict[str, float] = {}
    layer_max_weight: dict[str, float] = {}

    miss_prob = 1.0
    eff_evidence_count = 0.0

    for idx in ordered_indices:
        sig = signals[idx]
        c_i = max(0.0, min(0.99, float(signal_credibility.get(sig.signal_id, 0.5))))
        plat = (sig.platform or "").strip().lower()
        layer = get_platform_causal_layer(plat)
        art = _artifact_key(sig.url)
        tkey = _normalize_title_key(sig.title)
        orig = _publisher_origin_key(sig.url)

        same_plat_near_dup = any(
            (signals[j].platform or "").strip().lower() == plat
            and (
                float(raw_sim_matrix[idx, j]) >= syndication_sim_thresh
                or _is_same_hf_release(sig, signals[j])
            )
            for j in counted_indices
        )
        near_dup_count = sum(
            1 for j in counted_indices if float(raw_sim_matrix[idx, j]) >= syndication_sim_thresh
        )

        # 1. Pure same-platform duplicate or syndicated copy -> collapse completely (w = 0)
        if (
            (art and (plat, art) in seen_platform_artifacts)
            or (tkey and (plat, tkey) in seen_platform_titles)
            or same_plat_near_dup
        ):
            w_i = 0.0
        # 2. Same underlying paper/URL appearing on another platform -> discounted cross-platform echo
        elif art and artifact_counts[art] > 0:
            w_i = 0.45 / float(artifact_counts[art])
        # 3. Syndicated article / near-verbatim copy on another host/platform -> firmer discount
        elif (tkey and title_counts[tkey] > 0) or near_dup_count > 0:
            k_syn = max(title_counts[tkey] if tkey else 0, near_dup_count, 1)
            w_i = 0.35 / float(k_syn)
        # 4. Distinct article from the same single-publisher domain -> correlated origin discount
        elif orig and origin_counts[orig] > 0:
            w_i = 0.50 / float(origin_counts[orig])
        # 5. Independent evidence
        else:
            w_i = 1.0

        if w_i > 0.0:
            miss_prob *= (1.0 - c_i) ** w_i
            eff_evidence_count += w_i
            if w_i > platform_max_weight.get(plat, 0.0):
                platform_max_weight[plat] = w_i
            if w_i > layer_max_weight.get(layer, 0.0):
                layer_max_weight[layer] = w_i
            counted_indices.append(idx)
            if art:
                seen_platform_artifacts.add((plat, art))
                artifact_counts[art] += 1
            if tkey:
                seen_platform_titles.add((plat, tkey))
                title_counts[tkey] += 1
            if orig:
                origin_counts[orig] += 1

    evidence_conf = max(0.0, min(1.0, 1.0 - miss_prob))
    eff_platform_count = max(1.0, sum(platform_max_weight.values())) if eff_evidence_count > 0.0 else 0.0
    eff_layer_count = max(1.0, sum(layer_max_weight.values())) if eff_evidence_count > 0.0 else 0.0
    return evidence_conf, eff_evidence_count, eff_platform_count, eff_layer_count


def _agglomerative_average_linkage(
    sim_matrix: np.ndarray,
    threshold: float,
    min_link_threshold: float | None = None,
) -> list[list[int]]:
    """Order-independent Average-Linkage Agglomerative Clustering (UPGMA) with optional
    complete-linkage cohesion guard (`min_link_threshold`)."""
    n = int(sim_matrix.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    work = np.asarray(sim_matrix, dtype=np.float64).copy()
    work = 0.5 * (work + work.T)
    np.fill_diagonal(work, -1.0)

    min_work = work.copy() if min_link_threshold is not None else None

    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    sizes: dict[int, int] = {i: 1 for i in range(n)}
    active = np.ones(n, dtype=bool)

    while len(clusters) > 1:
        if min_work is not None and min_link_threshold is not None:
            eligible = np.where(min_work >= float(min_link_threshold), work, -1.0)
            flat_idx = int(np.argmax(eligible))
            a, b = divmod(flat_idx, n)
            best_sim = float(eligible[a, b])
        else:
            flat_idx = int(np.argmax(work))
            a, b = divmod(flat_idx, n)
            best_sim = float(work[a, b])

        if best_sim < threshold or a == b or not active[a] or not active[b]:
            break

        if a > b:
            a, b = b, a

        s_a = sizes[a]
        s_b = sizes[b]
        s_new = s_a + s_b

        new_row = (s_a * work[a] + s_b * work[b]) / float(s_new)
        work[a, :] = np.where(active, new_row, -1.0)
        work[:, a] = work[a, :]
        work[a, a] = -1.0

        if min_work is not None:
            new_min = np.minimum(min_work[a], min_work[b])
            min_work[a, :] = np.where(active, new_min, -1.0)
            min_work[:, a] = min_work[a, :]
            min_work[a, a] = -1.0

        active[b] = False
        work[b, :] = -1.0
        work[:, b] = -1.0
        if min_work is not None:
            min_work[b, :] = -1.0
            min_work[:, b] = -1.0

        clusters[a].extend(clusters.pop(b))
        sizes[a] = s_new
        del sizes[b]

    return list(clusters.values())


def enrich_signal_velocities(
    signals: list[ExternalSignal],
    state_store: StateStore,
    baselines: dict[str, tuple[float, float, int] | None] | None = None,
) -> list[ExternalSignal]:
    """Compute real engagement rates, true signed acceleration over >=30m windows, and baseline z-scores."""
    # Read baselines before storing this run's snapshots so a signal is never compared with itself.
    if baselines is None:
        baselines = {p: state_store.get_platform_rate_baseline(p) for p in {s.platform for s in signals}}

    for sig in signals:
        eng_total = sig.score + 2.0 * sig.comments + 1.5 * sig.shares
        eng_rate = eng_total / max(1.0, sig.age_hours)
        sig.engagement_total = round(eng_total, 2)
        sig.engagement_rate_per_hour = round(eng_rate, 3)

        dt_now = _parse_iso(sig.fetched_at_utc)
        # Require >=30 minutes between baseline and current observation so fast 4-10 minute scans
        # never amplify discrete Poisson upvote/comment jitter, and compute signed acceleration
        # (`recent_rate - prev_rate`) instead of mistaking steady speed for acceleration. A level score has no
        # running count to take a recent rate from: its change counts at the same age as the score itself.
        cutoff_iso = (dt_now - timedelta(hours=MIN_ACCEL_WINDOW_HOURS) + timedelta(seconds=1)).isoformat()
        prev = state_store.get_previous_snapshot(sig.signal_id, before_utc=cutoff_iso)
        if prev is not None:
            dt_prev = _parse_iso(str(prev["observed_at_utc"]))
            elapsed_h = (dt_now - dt_prev).total_seconds() / 3600.0
            if (MIN_ACCEL_WINDOW_HOURS - 1e-6) <= elapsed_h <= MAX_ACCEL_WINDOW_HOURS:
                delta_eng = eng_total - float(prev["engagement_total"])
                if sig.platform in _LEVEL_SCORE_PLATFORMS:
                    acceleration = delta_eng / max(1.0, sig.age_hours)
                else:
                    recent_rate = max(0.0, delta_eng) / elapsed_h
                    acceleration = recent_rate - float(prev["engagement_rate_per_hour"])
                sig.delta_engagement = round(max(0.0, delta_eng), 2)
                sig.delta_rate_per_hour = round(acceleration, 3)

        baseline = baselines.get(sig.platform)
        if baseline is not None:
            mean, std, _ = baseline
            sig.velocity_z_score = round((eng_rate - mean) / std, 3)
            sig.has_historical_baseline = True
        else:
            sig.velocity_z_score = None
            sig.has_historical_baseline = False

        state_store.record_snapshot(
            signal_id=sig.signal_id,
            platform=sig.platform,
            observed_at_utc=sig.fetched_at_utc,
            score=sig.score,
            comments=sig.comments,
            shares=sig.shares,
            engagement_total=eng_total,
            engagement_rate_per_hour=eng_rate,
        )

    return signals


def detect_external_trends(
    signals: list[ExternalSignal],
    state_store: StateStore,
    embedding_engine: EmbeddingEngine | None = None,
    similarity_threshold: float = 0.28,
    dense_cluster_threshold: float | None = None,
    top_n: int | None = 12,
) -> list[ExternalTrendCluster]:
    """Enrich external signals with historically anchored velocity & dependence-discounted
    Empirical-Bayes confidence, link exact artifacts, cluster via cohesion-guarded UPGMA,
    score forward cross-layer causal propagation (L1->L2->L3), and rank."""
    if not signals:
        return []

    # Read historical 14-day baselines ONCE before storing this run's snapshots.
    hist_baselines = {p: state_store.get_platform_rate_baseline(p) for p in {s.platform for s in signals}}
    enrich_signal_velocities(signals, state_store, baselines=hist_baselines)

    # Compute within-platform mid-rank percentiles (0.0 -> 1.0), batch medians, and historically
    # anchored reference rates on deduplicated unique stories.
    by_platform: dict[str, list[ExternalSignal]] = defaultdict(list)
    for sig in signals:
        by_platform[sig.platform].append(sig)

    platform_pct: dict[str, float] = {}
    platform_sizes: dict[str, int] = {}
    platform_median_rate: dict[str, float] = {}
    platform_ref_rate: dict[str, float] = {}
    platform_median_eng: dict[str, float] = {}
    for plat, plat_sigs in by_platform.items():
        unique_sigs, rep_map = _deduplicate_platform_signals(plat_sigs)
        ordered = sorted(unique_sigs, key=lambda s: s.engagement_rate_per_hour)
        n = len(ordered)
        platform_sizes[plat] = n
        denom = max(1, n - 1)
        rates = [s.engagement_rate_per_hour for s in ordered]
        unique_pct: dict[str, float] = {}
        for s in ordered:
            # Equal engagement gets equal standing: the middle of the ranks the tied stories occupy.
            first, last = bisect_left(rates, s.engagement_rate_per_hour), bisect_right(rates, s.engagement_rate_per_hour) - 1
            unique_pct[s.signal_id] = (0.5 * (first + last) / denom) if n > 1 else 0.5
        for s in plat_sigs:
            rep_id = rep_map.get(s.signal_id, s.signal_id)
            platform_pct[s.signal_id] = unique_pct.get(rep_id, 0.5)
        batch_med_rate = max(1.0, _median(rates))
        platform_median_rate[plat] = batch_med_rate
        # Anchor intensity & acceleration scaling on the 14-day historical mean when available so a
        # platform-wide 10x surge or 10x slump moves `trend_score` instead of cancelling out completely,
        # while falling back to the batch median on cold start to preserve cross-platform fairness.
        hist_bl = hist_baselines.get(plat)
        platform_ref_rate[plat] = max(1.0, float(hist_bl[0])) if hist_bl is not None else batch_med_rate
        platform_median_eng[plat] = max(
            1.0, _median([s.engagement_total for s in ordered])
        )

    # Per-signal Empirical-Bayes credibility c(s) = E / (E + prior).
    signal_credibility: dict[str, float] = {}
    for sig in signals:
        if platform_sizes.get(sig.platform, 0) >= 3:
            prior = max(1.0, 0.5 * platform_median_eng.get(sig.platform, 1.0))
        else:
            prior = _SMALL_PLATFORM_ENGAGEMENT_PRIOR
        eng = max(0.0, float(sig.engagement_total))
        signal_credibility[sig.signal_id] = eng / (eng + prior) if (eng + prior) > 0 else 0.0

    # Use focused match_text() so external signal vectors stay cached and directly
    # reusable as cluster centroids in Track 2A without re-embedding.
    texts = [s.match_text() for s in signals]
    tfidf_sparse, idf, _ = compute_tfidf_sparse(texts)

    dense_mat: np.ndarray | None = None
    backend = "tfidf_bm25"
    if embedding_engine is not None:
        dense_mat, backend = embedding_engine.embed_texts(texts)

    dense_floor = (
        float(dense_cluster_threshold)
        if dense_cluster_threshold is not None
        else float(os.getenv("DENSE_CLUSTER_THRESHOLD", "0.80"))
    )
    is_dense = dense_mat is not None and dense_mat.shape[0] == len(signals)
    if is_dense and dense_mat is not None:
        raw_sim_matrix = np.clip(dense_mat @ dense_mat.T, 0.0, 1.0)
        eff_threshold = max(dense_floor, similarity_threshold)
        min_link_floor = max(0.66, eff_threshold - 0.08)
    else:
        raw_sim_matrix = sparse_cosine_similarity_matrix(tfidf_sparse, tfidf_sparse)
        eff_threshold = similarity_threshold
        min_link_floor = max(0.10, eff_threshold * 0.5)
        backend = "tfidf_bm25"

    # Guarantee cross-platform signals referencing the exact same URL or arXiv ID merge together
    # while isolating distinct Hugging Face model/Space repos so unrelated artifacts never collapse together.
    sim_matrix = _apply_exact_artifact_links(raw_sim_matrix, signals)
    sim_matrix = _apply_hf_model_isolation(sim_matrix, signals)

    cluster_indices = _agglomerative_average_linkage(
        sim_matrix,
        eff_threshold,
        min_link_threshold=min_link_floor,
    )

    clusters: list[ExternalTrendCluster] = []
    for members in cluster_indices:
        member_sigs = [signals[i] for i in members]
        member_sigs.sort(
            key=lambda s: (
                platform_pct.get(s.signal_id, 0.5),
                s.engagement_rate_per_hour / platform_ref_rate.get(s.platform, 1.0),
                s.velocity_z_score if s.velocity_z_score is not None else -1e9,
                s.engagement_rate_per_hour,
            ),
            reverse=True,
        )
        lead = member_sigs[0]
        platforms = sorted({s.platform for s in member_sigs})
        causal_layers = sorted({get_platform_causal_layer(p) for p in platforms})
        prop_stage = _classify_propagation_stage(causal_layers)

        total_eng = sum(s.engagement_total for s in member_sigs)
        max_rate = max(s.engagement_rate_per_hour for s in member_sigs)
        delta_rates = [s.delta_rate_per_hour for s in member_sigs if s.delta_rate_per_hour is not None]
        max_delta = max(delta_rates) if delta_rates else None
        z_scores = [s.velocity_z_score for s in member_sigs if s.velocity_z_score is not None]
        avg_z = (sum(z_scores) / len(z_scores)) if z_scores else None

        (
            evidence_conf,
            eff_evidence_count,
            eff_platform_count,
            eff_layer_count,
        ) = _compute_cluster_evidence_confidence(
            member_indices=members,
            signals=signals,
            signal_credibility=signal_credibility,
            raw_sim_matrix=raw_sim_matrix,
            is_dense=is_dense,
        )

        term_counts: Counter[str] = Counter()
        for s in member_sigs:
            for tok in set(tokenize_technical(f"{s.title} {' '.join(s.tags)}")):
                term_counts[tok] += 1
        top_terms = sorted(
            term_counts.keys(),
            key=lambda t: (term_counts[t], idf.get(t, 1.0)),
            reverse=True,
        )[:8]

        # 1. Platform-normalized engagement velocity (mid-rank percentile + historically anchored intensity)
        best_vel_pts = 0.0
        for s in member_sigs:
            if platform_sizes.get(s.platform, 0) >= 3:
                rel_rate = s.engagement_rate_per_hour / platform_ref_rate.get(s.platform, 1.0)
                pts = 32.0 * platform_pct.get(s.signal_id, 0.5) + min(
                    13.0, 6.5 * math.log1p(rel_rate)
                )
            elif s.platform in _EVENT_SHOCK_PLATFORMS:
                pts = min(30.0, 7.5 * math.log1p(s.engagement_rate_per_hour))
            else:
                pts = min(45.0, 12.0 * math.log1p(s.engagement_rate_per_hour))
            if pts > best_vel_pts:
                best_vel_pts = pts
        velocity_pts = min(45.0, best_vel_pts)

        # 2. Dependence-discounted cross-platform + temporally ordered cross-layer propagation bonus
        causal_order_mult = _causal_layer_order_factor(member_sigs)
        platform_pts = min(
            25.0,
            10.0 * max(0.0, eff_platform_count - 1.0)
            + 6.0 * max(0.0, eff_layer_count - 1.0) * causal_order_mult,
        )

        # 3. Effective independent evidence volume bonus
        volume_pts = min(15.0, 5.0 * math.log1p(max(1.0, eff_evidence_count)))

        # 4. Signed true acceleration (>=30m window) + signed 14-day historical baseline z-score
        accel_pts = 0.0
        rel_accels = [
            s.delta_rate_per_hour / platform_ref_rate.get(s.platform, 1.0)
            for s in member_sigs
            if s.delta_rate_per_hour is not None
        ]
        if rel_accels:
            best_rel_accel = max(rel_accels)
            if best_rel_accel > 0.0:
                accel_pts += min(10.0, 5.0 * math.log1p(best_rel_accel))
            elif best_rel_accel < 0.0:
                accel_pts -= min(5.0, 2.5 * math.log1p(-best_rel_accel))
        if avg_z is not None:
            if avg_z > 0.0:
                accel_pts += min(10.0, 4.0 * avg_z)
            elif avg_z < 0.0:
                accel_pts -= min(4.0, 2.0 * abs(avg_z))

        raw_score = max(0.0, min(100.0, velocity_pts + platform_pts + volume_pts + accel_pts))
        credibility_mult = 0.25 + 0.75 * evidence_conf
        trend_score = round(max(0.0, min(100.0, raw_score * credibility_mult)), 2)

        centroid_vec: list[float] | None = None
        centroid_backend = ""
        if is_dense and dense_mat is not None:
            mean_vec = np.mean(dense_mat[members], axis=0).astype(np.float32)
            norm = float(np.linalg.norm(mean_vec))
            if norm > 0.0:
                mean_vec = mean_vec / norm
            centroid_vec = mean_vec.tolist()
            centroid_backend = backend

        cid = hashlib.sha1(f"{lead.title}:{','.join(platforms)}".encode("utf-8")).hexdigest()[:12]
        clusters.append(
            ExternalTrendCluster(
                cluster_id=f"ext_{cid}",
                label=lead.title[:120],
                signals=member_sigs,
                platforms=platforms,
                total_engagement=round(total_eng, 2),
                max_engagement_rate_per_hour=round(max_rate, 3),
                max_delta_rate_per_hour=round(max_delta, 3) if max_delta is not None else None,
                avg_velocity_z=round(avg_z, 3) if avg_z is not None else None,
                has_historical_baseline=bool(z_scores),
                evidence_confidence=round(evidence_conf, 3),
                effective_evidence_count=round(eff_evidence_count, 2),
                causal_layers=causal_layers,
                propagation_stage=prop_stage,
                trend_score=trend_score,
                top_terms=top_terms,
                similarity_backend=backend,
                centroid_embedding=centroid_vec,
                centroid_backend=centroid_backend,
            )
        )

    clusters.sort(
        key=lambda c: (
            c.trend_score,
            c.evidence_confidence,
            len(c.causal_layers),
            len(c.platforms),
            max((platform_pct.get(s.signal_id, 0.5) for s in c.signals), default=0.0),
            c.avg_velocity_z if c.avg_velocity_z is not None else -1e9,
            c.max_engagement_rate_per_hour,
        ),
        reverse=True,
    )
    return clusters if top_n is None else clusters[:top_n]
