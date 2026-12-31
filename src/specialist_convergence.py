"""Phase 2 Isolated Cross-Bot Specialist Convergence Radar (Zero Circular Leakage).

Detects emerging industry waves where >=2 genuinely independent specialist publishers
(e.g., Semiconductor Engineering + TrendForce + DIGITIMES + arXiv) converge on the same
technological development within 48h — even BEFORE Hacker News, GitHub, or Techmeme notice.

Architectural guarantees:
- Strictly isolated from Output 1 (`external_trends`) and Track 2A: NEVER mixes DB items
  into external trend discovery (preserving zero circular leakage).
- Reuses `EmbeddingEngine` (100% SQLite cache hits after Track 2A -> zero extra embedding cost)
  with transparent sparse TF-IDF fallback.
- Enforces strict fail-closed freshness (`resolve_item_freshness_utc`) and excludes automated
  GitHub CI/nightly/RC tags (sharing `_AUTO_RELEASE_TAG_RE` from `external_collectors`).
- Counts the site that published a story, not the channel that delivered it: a Hacker News or Techmeme
  record stands for the site it links to, so it never confirms that same site a second time.
- Collapses exact artifact variants (`/abs/` vs `/pdf/`, `http`/`www`, `/index.html`),
  LaTeX-formatted duplicate titles (`$\\mathsf{AC}^0$` vs `AC^0`, `$\\mathbb{Z}_q$`),
  high-overlap title mirrors, and one text published in two places under different titles BEFORE counting
  independent publishers. The same rules hold for every site: no list of sites that cannot confirm each other.
- Uses `StateStore` cooldown persistence tracked across ALL cluster member artifact keys so
  recurring daemon cycles do not re-alert unchanged convergence clusters even when the same
  publisher posts a higher-relevance follow-up that changes the lead story.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np

from src.db_bridge import DB_FUTURE_TIMESTAMP_SKEW_HOURS
from src.external_collectors import _AUTO_RELEASE_TAG_RE, _TECHMEME_INTERNAL_HOSTS, canonicalize_url
from src.models import BotDBItem, ExternalTrendCluster, SpecialistConvergenceCluster
from src.security_utils import strip_html
from src.similarity import (
    EmbeddingEngine,
    compute_tfidf_sparse,
    sparse_cosine_similarity_matrix,
    tokenize_technical,
)
from src.state_store import StateStore
from src.time_utils import resolve_item_freshness_utc
from src.trend_detector import (
    _agglomerative_average_linkage,
    _artifact_key,
    _normalize_title_key,
)

log = logging.getLogger(__name__)

# Strips LaTeX formatting macros before title comparison so `$\mathsf{AC}^0$` / `$\mathbb{Z}_q$` match plain text
_LATEX_CMD_RE = re.compile(
    r"\\(?:mathsf|mathrm|mathbf|mathcal|mathit|mathtt|mathbb|mathfrak|mathscr|textbf|textit|text|emph|operatorname)\b",
    re.IGNORECASE,
)
_LINK_RE = re.compile(r"""href=["'](https?://[^"']+)""", re.IGNORECASE)
# Techmeme's byline, as in `Debby Wu / Bloomberg : Moonshot AI unveils ..` or `OpenAI : OpenAI launches ..`
_TECHMEME_BYLINE_RE = re.compile(r"^(?:[^:]{0,80} / )?([^\s:/@][^:/]{0,39}?) ?: ")
# One text published in two places (an abstract reprinted by a magazine, a paper in two archives, a wire story) is one
# source. In real items, reprints share 58-86% of their five-word runs, and different texts on one event at most 19%.
SAME_TEXT_SHARE = 0.4
MIN_TEXT_RUNS = 15


def _normalize_convergence_title(title: str) -> str:
    """Normalize titles while stripping LaTeX math formatting macros for mirror detection."""
    cleaned = _LATEX_CMD_RE.sub(" ", title or "")
    cleaned = cleaned.replace("$", " ").replace("{", "").replace("}", "").replace("^", "").replace("_", " ")
    return _normalize_title_key(cleaned)


def _title_token_jaccard(norm_a: str, norm_b: str) -> float:
    """Jaccard similarity over >=3-char title tokens (catches dual-posted papers with minor suffixes)."""
    if not norm_a or not norm_b:
        return 0.0
    sa = {w for w in norm_a.split() if len(w) >= 3}
    sb = {w for w in norm_b.split() if len(w) >= 3}
    if len(sa) < 3 or len(sb) < 3:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _is_automated_ci_release_url(url: str) -> bool:
    parsed = urlsplit((url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "github.com":
        return False
    m = re.search(r"/releases/tag/(.+)$", unquote(parsed.path or ""), re.IGNORECASE)
    if not m:
        return False
    return bool(_AUTO_RELEASE_TAG_RE.search(m.group(1).strip("/")))


def _five_word_runs(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return set(zip(*(words[i:] for i in range(5))))


def _is_same_text(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> bool:
    shorter = min(len(a), len(b))
    return shorter >= MIN_TEXT_RUNS and len(a & b) >= SAME_TEXT_SHARE * shorter


def _publisher_family_key(item: BotDBItem) -> str:
    """The site that published the story. Sub-feeds (`arXiv / cs.AR`, `arXiv / cs.LG`) and URL mirrors count as one.

    Hacker News and Techmeme pass on stories of other sites. A Hacker News record already carries the link.
    A Techmeme record carries Techmeme's own page; the article is linked in its text or, once a bot has removed
    the links, only named by its publisher (`OpenAI` stands for openai.com)."""
    src = (item.source or "").strip().lower()
    parsed = urlsplit((item.url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    if host == "techmeme.com":
        for link in _LINK_RE.findall(item.raw_summary or ""):
            linked = urlsplit(canonicalize_url(link))
            linked_host = linked.netloc.removeprefix("www.")
            if linked_host and linked_host not in _TECHMEME_INTERNAL_HOSTS:
                parsed, host = linked, linked_host
                break
        else:
            byline = _TECHMEME_BYLINE_RE.match(strip_html(item.raw_summary))
            if byline:
                host = re.sub(r"[\W_]", "", byline.group(1)).lower() + ".com"

    if host.endswith("arxiv.org") or "arxiv" in src:
        return "arxiv"
    if host.endswith("biorxiv.org") or "biorxiv" in src:
        return "biorxiv"
    if host.endswith("medrxiv.org") or "medrxiv" in src:
        return "medrxiv"
    if host == "github.com":
        parts = [p for p in parsed.path.split("/") if p]
        return f"github:{parts[0].lower()}" if parts else "github"
    if "github" in src and not host:
        return "github"
    if host == "huggingface.co" or "hugging face" in src or "huggingface" in src:
        return "huggingface"
    if host == "news.ycombinator.com":
        return "hacker_news"
    if host:
        return host
    return src or item.bot_name


def _publisher_name(item: BotDBItem) -> str:
    """For comparing publishers: `metr.org` and the byline `METR`, taken for metr.com, are one publisher."""
    return _publisher_family_key(item).rsplit(".", 1)[0]


def detect_specialist_convergence(
    db_items: list[BotDBItem],
    external_trends: list[ExternalTrendCluster] | None = None,
    embedding_engine: EmbeddingEngine | None = None,
    state_store: StateStore | None = None,
    lookback_hours: int = 48,
    min_relevance: float = 7.5,
    min_independent_publishers: int = 2,
    dense_threshold: float = 0.78,
    sparse_threshold: float = 0.32,
    max_clusters: int = 5,
    cooldown_hours: int = 48,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Cluster fresh (<=48h) upstream bot DB records via cohesion-guarded UPGMA and surface
    topics where >=2 genuinely independent specialist publishers converge."""
    if not db_items or max_clusters <= 0:
        return []

    now = now_utc or datetime.now(timezone.utc)
    prior_clusters = (
        state_store.get_convergence_alert_history(lookback_hours=cooldown_hours, now_utc=now)
        if (state_store is not None and cooldown_hours > 0)
        else {}
    )
    prior_by_member_key: dict[str, tuple[str, int]] = {}
    for p_ckey, p_rec in prior_clusters.items():
        p_pubs = int(p_rec.get("independent_publishers") or 0)
        all_keys = [p_ckey] + list(p_rec.get("member_keys") or [])
        for mk in all_keys:
            if not mk:
                continue
            prev = prior_by_member_key.get(mk)
            if prev is None or p_pubs > prev[1]:
                prior_by_member_key[mk] = (p_ckey, p_pubs)

    # 1. Strict fail-closed freshness filter + cross-bot artifact deduplication (preserving all contributing bots)
    fresh_by_artifact: dict[str, tuple[BotDBItem, float]] = {}
    bots_by_artifact: dict[str, set[str]] = {}
    for item in db_items:
        if not item.url or item.relevance_score < float(min_relevance):
            continue
        if _is_automated_ci_release_url(item.url):
            continue
        is_fresh, _eff_dt, age_h, _reason = resolve_item_freshness_utc(
            published_at=item.published_at,
            created_at=item.created_at,
            url=item.url,
            source_type=item.source_type,
            now_utc=now,
            lookback_hours=lookback_hours,
            max_future_skew_hours=DB_FUTURE_TIMESTAMP_SKEW_HOURS,
        )
        if not is_fresh or age_h is None:
            continue

        akey = _artifact_key(item.url) or canonicalize_url(item.url)
        if not akey:
            continue
        bots_by_artifact.setdefault(akey, set()).add(item.bot_name)
        prev = fresh_by_artifact.get(akey)
        if prev is None or (item.relevance_score, -age_h) > (prev[0].relevance_score, -prev[1]):
            fresh_by_artifact[akey] = (item, age_h)

    fresh_entries = [(akey, it, age) for akey, (it, age) in fresh_by_artifact.items()]
    if len(fresh_entries) < max(2, int(min_independent_publishers)):
        return []

    # Cap to top 250 freshest/highest-conviction rows so UPGMA O(N^2) stays sub-50ms on 1 vCPU
    if len(fresh_entries) > 250:
        fresh_entries.sort(key=lambda triple: (triple[1].relevance_score, -triple[2]), reverse=True)
        fresh_entries = fresh_entries[:250]

    akeys = [t[0] for t in fresh_entries]
    items = [t[1] for t in fresh_entries]
    ages = [t[2] for t in fresh_entries]
    texts = [it.match_text() for it in items]

    # 2. Compute pairwise similarity matrix (reusing cached OpenRouter embeddings when enabled)
    tfidf_sparse, idf, _ = compute_tfidf_sparse(texts)
    dense_mat: np.ndarray | None = None
    dense_backend = ""
    if embedding_engine is not None and getattr(embedding_engine, "enabled", False):
        dm, dbk = embedding_engine.embed_texts(texts)
        if dm is not None and dm.ndim == 2 and dm.shape[0] == len(items) and dm.shape[1] > 0:
            dense_mat = dm
            dense_backend = dbk

    is_dense = dense_mat is not None
    if is_dense and dense_mat is not None:
        raw_sim = np.clip(dense_mat @ dense_mat.T, 0.0, 1.0)
        eff_thresh = float(dense_threshold)
        min_link_thresh = max(0.68, eff_thresh - 0.08)
    else:
        raw_sim = sparse_cosine_similarity_matrix(tfidf_sparse, tfidf_sparse)
        eff_thresh = float(sparse_threshold)
        min_link_thresh = max(0.14, eff_thresh * 0.5)

    # Order-independent UPGMA clustering with pairwise cohesion floor
    cluster_indices = _agglomerative_average_linkage(
        raw_sim,
        eff_thresh,
        min_link_threshold=min_link_thresh,
    )

    # Prepare Output 1 external trend comparison (exact artifact keys + semantic cosine)
    ext_list = external_trends or []
    ext_artifact_to_label: dict[str, str] = {}
    for ext_t in ext_list:
        for sig in ext_t.signals:
            ek = _artifact_key(sig.url)
            if ek and ek not in ext_artifact_to_label:
                ext_artifact_to_label[ek] = ext_t.label[:90]

    ext_dense: np.ndarray | None = None
    ext_sparse: list[dict[str, float]] = []
    if ext_list:
        if (
            is_dense
            and dense_mat is not None
            and all(bool(t.centroid_embedding) and t.centroid_backend == dense_backend for t in ext_list)
        ):
            cand_ext = np.asarray([t.centroid_embedding for t in ext_list], dtype=np.float32)
            if cand_ext.ndim == 2 and cand_ext.shape[1] == dense_mat.shape[1]:
                ext_dense = cand_ext
        if ext_dense is None:
            ext_texts = [t.match_text() for t in ext_list]
            all_sp, _, _ = compute_tfidf_sparse(texts + ext_texts)
            ext_sparse = all_sp[len(texts) :]
            tfidf_for_ext = all_sp[: len(texts)]
        else:
            tfidf_for_ext = tfidf_sparse
    else:
        tfidf_for_ext = tfidf_sparse

    ext_sat_thresh = 0.78 if (is_dense and ext_dense is not None) else 0.45
    # Keep near-duplicate collapse at 0.93 dense so genuinely independent venues covering the exact
    # same tight yield bottleneck (0.88-0.92 cosine) still surface cleanly.
    near_dup_thresh = 0.93 if is_dense else 0.84

    clusters: list[tuple[str, list[str], SpecialistConvergenceCluster]] = []
    for members in cluster_indices:
        if len(members) < min_independent_publishers:
            continue

        ordered_m = sorted(
            members,
            key=lambda idx: (items[idx].relevance_score, -ages[idx], items[idx].composite_id),
            reverse=True,
        )

        # Collapse identical/LaTeX-variant titles and near-verbatim copies before counting independent publishers.
        independent_members: list[int] = []
        kept_titles: list[str] = []
        kept_runs: list[set[tuple[str, ...]]] = []
        seen_titles: set[str] = set()
        seen_pubs: dict[str, int] = {}
        for idx in ordered_m:
            it = items[idx]
            tkey = _normalize_convergence_title(it.title)
            if tkey and tkey in seen_titles:
                continue
            if tkey and any(_title_token_jaccard(tkey, prev_t) >= 0.72 for prev_t in kept_titles):
                continue
            if any(float(raw_sim[idx, prev_i]) >= near_dup_thresh for prev_i in independent_members):
                continue
            pub = _publisher_name(it)
            if pub in seen_pubs:
                continue
            runs = _five_word_runs(it.summary_text())
            if any(_is_same_text(runs, prev_runs) for prev_runs in kept_runs):
                continue
            seen_pubs[pub] = idx
            if tkey:
                seen_titles.add(tkey)
            kept_titles.append(tkey)
            kept_runs.append(runs)
            independent_members.append(idx)

        n_indep_pubs = len(independent_members)
        if n_indep_pubs < int(min_independent_publishers):
            continue

        cluster_items = [items[i] for i in independent_members]
        cluster_ages = [ages[i] for i in independent_members]
        lead = cluster_items[0]
        publishers = sorted({_publisher_family_key(it) for it in cluster_items})
        bots_set: set[str] = set()
        for idx in independent_members:
            bots_set.update(bots_by_artifact.get(akeys[idx], {items[idx].bot_name}))
        bots = sorted(bots_set)
        max_rel = max(it.relevance_score for it in cluster_items)
        avg_rel = sum(it.relevance_score for it in cluster_items) / len(cluster_items)
        newest_age = min(cluster_ages)

        # Check Output 1 confirmation via exact artifact key first, then semantic similarity
        already_in_ext = False
        matched_ext_label = ""
        for idx in independent_members:
            ext_lbl = ext_artifact_to_label.get(akeys[idx])
            if ext_lbl:
                already_in_ext = True
                matched_ext_label = ext_lbl
                break

        if not already_in_ext and ext_list:
            if is_dense and dense_mat is not None and ext_dense is not None:
                c_vec = np.mean(dense_mat[independent_members], axis=0).astype(np.float32)
                c_norm = float(np.linalg.norm(c_vec))
                if c_norm > 0.0:
                    c_vec /= c_norm
                sims_ext = np.clip(ext_dense @ c_vec, 0.0, 1.0)
                best_e = int(np.argmax(sims_ext))
                if float(sims_ext[best_e]) >= ext_sat_thresh:
                    already_in_ext = True
                    matched_ext_label = ext_list[best_e].label[:90]
            elif ext_sparse:
                sub_sp = [tfidf_for_ext[i] for i in independent_members]
                sims_mat = sparse_cosine_similarity_matrix(sub_sp, ext_sparse)
                max_per_ext = np.max(sims_mat, axis=0)
                best_e = int(np.argmax(max_per_ext))
                if float(max_per_ext[best_e]) >= ext_sat_thresh:
                    already_in_ext = True
                    matched_ext_label = ext_list[best_e].label[:90]

        # Stable cluster cooldown check across ALL cluster member artifact keys so a stronger
        # follow-up from an already-counted publisher never rotates the lead key and re-alerts.
        member_keys = list(dict.fromkeys(akeys[idx] for idx in ordered_m if akeys[idx]))
        matched_prior_key: str | None = None
        max_prior_pubs = 0
        for mk in member_keys:
            hit = prior_by_member_key.get(mk)
            if hit is not None:
                if hit[1] >= max_prior_pubs:
                    max_prior_pubs = hit[1]
                    matched_prior_key = hit[0]
        prior_rec = prior_clusters.get(matched_prior_key or "", {})
        known_pubs = set(prior_rec.get("publishers") or [])
        if matched_prior_key is not None:
            # Alerts stored without publisher names, or with a channel in place of the site, can only be compared by count.
            by_name = bool(known_pubs) and not known_pubs & {"hacker_news", "techmeme.com"}
            has_news = bool(set(publishers) - known_pubs) if by_name else n_indep_pubs > max_prior_pubs
            if not has_news:
                if state_store is not None:
                    state_store.extend_convergence_members(
                        matched_prior_key, [*(prior_rec.get("member_keys") or []), *member_keys]
                    )
                continue
        cluster_key = matched_prior_key or akeys[independent_members[0]]

        # Transparent 0-100 Specialist Convergence Score
        pub_pts = min(38.0, 22.0 + 8.0 * (n_indep_pubs - 2))
        bot_pts = min(16.0, 10.0 * (len(bots) - 1)) if len(bots) >= 2 else 0.0
        rel_norm = max(0.0, min(1.0, ((0.6 * max_rel + 0.4 * avg_rel) - 7.0) / 3.0))
        rel_pts = 28.0 * (rel_norm ** 1.2)
        fresh_pts = 18.0 * math.exp(-math.log(2.0) * (newest_age / 24.0))
        conv_score = round(min(100.0, pub_pts + bot_pts + rel_pts + fresh_pts), 1)

        term_counts: Counter[str] = Counter()
        for it in cluster_items:
            for tok in set(tokenize_technical(f"{it.title} {it.specific_tech}")):
                term_counts[tok] += 1
        top_terms = sorted(
            term_counts.keys(),
            key=lambda t: (term_counts[t], idf.get(t, 1.0)),
            reverse=True,
        )[:6]

        cid = hashlib.sha1(f"conv:{lead.title}:{','.join(publishers)}".encode("utf-8")).hexdigest()[:12]
        clusters.append(
            (
                cluster_key,
                member_keys,
                SpecialistConvergenceCluster(
                    cluster_id=f"conv_{cid}",
                    label=lead.title[:120],
                    convergence_score=conv_score,
                    independent_publishers=n_indep_pubs,
                    publishers=publishers,
                    bots=bots,
                    item_count=len(cluster_items),
                    max_relevance_score=round(max_rel, 1),
                    avg_relevance_score=round(avg_rel, 2),
                    newest_age_hours=round(newest_age, 1),
                    already_in_output1=already_in_ext,
                    matched_external_trend=matched_ext_label,
                    lead_url=lead.url,
                    lead_bot_name=lead.bot_name,
                    lead_item_id=lead.item_id,
                    lead_why_it_matters=lead.why_it_matters,
                    top_terms=top_terms,
                    items=[
                        {
                            "bot_name": it.bot_name,
                            "db_item_id": it.item_id,
                            "title": it.title,
                            "url": it.url,
                            "source": it.source,
                            "publisher_family": _publisher_family_key(it),
                            "relevance_score": it.relevance_score,
                        }
                        for it in cluster_items[:6]
                    ],
                ),
            )
        )

    clusters.sort(
        key=lambda triple: (
            not triple[2].already_in_output1,
            triple[2].convergence_score,
            triple[2].independent_publishers,
            triple[2].max_relevance_score,
        ),
        reverse=True,
    )
    selected = clusters[:max_clusters]
    if state_store is not None and selected:
        state_store.record_convergence_alerts(
            [
                {
                    "cluster_key": ckey,
                    "member_keys": mkeys,
                    "label": cl.label,
                    "independent_publishers": cl.independent_publishers,
                    "publishers": [*cl.publishers, *(prior_clusters.get(ckey, {}).get("publishers") or [])],
                    "already_in_output1": cl.already_in_output1,
                }
                for ckey, mkeys, cl in selected
            ],
            surfaced_at_utc=now.isoformat(),
        )
    return [cl.to_dict() for _, _, cl in selected]
