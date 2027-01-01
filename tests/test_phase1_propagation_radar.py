"""Regression tests for Phase 1 $0 3-Layer Causal Propagation Radar (L1/L2/L3 collectors,
SSRF/XXE input validation, cross-layer scoring, and Track 2A origin accounting)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from src.external_collectors import (
    collect_all_external_signals,
    collect_bluesky_public_feeds,
    collect_github_core_releases,
    collect_hf_trending_models,
    collect_mastodon_trending_links,
    collect_techmeme_clusters,
)
from src.matcher import _infer_db_origin_platform, match_db_items_to_external_trends
from src.models import BotDBItem, ExternalSignal, ExternalTrendCluster, get_platform_causal_layer
from src.security_utils import (
    validate_bluesky_feed_uri,
    validate_github_repo_slug,
    validate_mastodon_instance,
)
from src.state_store import StateStore
from src.telegram_notifier import format_telegram_report_html
from src.trend_detector import _artifact_key, _classify_propagation_stage, detect_external_trends


class _DummyResponse:
    def __init__(
        self,
        status_code: int = 200,
        payload: Any = None,
        text: str = "",
        content: bytes | None = None,
    ) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.content = content if content is not None else self.text.encode("utf-8")

    def json(self) -> Any:
        return self._payload


def test_phase1_security_validators_block_ssrf_and_path_injection() -> None:
    assert validate_mastodon_instance("hachyderm.io") == "hachyderm.io"
    assert validate_mastodon_instance("https://sigmoid.social/") == "sigmoid.social"
    assert validate_mastodon_instance("127.0.0.1") is None
    assert validate_mastodon_instance("169.254.169.254") is None
    assert validate_mastodon_instance("localhost") is None
    assert validate_mastodon_instance("metadata.google.internal") is None
    assert validate_mastodon_instance("evil.com/api?x=1") is None
    assert validate_mastodon_instance("user@hachyderm.io") is None

    assert validate_github_repo_slug("vllm-project/vllm") == "vllm-project/vllm"
    assert validate_github_repo_slug("NVIDIA/TensorRT-LLM") == "NVIDIA/TensorRT-LLM"
    assert validate_github_repo_slug("../../etc/passwd") is None
    assert validate_github_repo_slug("owner/repo?foo=1") is None
    assert validate_github_repo_slug("singleword") is None

    assert (
        validate_bluesky_feed_uri("at://did:plc:abc123456/app.bsky.feed.generator/ai-ml")
        == "at://did:plc:abc123456/app.bsky.feed.generator/ai-ml"
    )
    assert validate_bluesky_feed_uri("https://evil.com/feed") is None
    assert validate_bluesky_feed_uri("at://did:plc:abc/app.bsky.feed.post/123") is None


def test_hf_trending_models_and_spaces_filters_low_traction_quant_mirrors_and_old_edits() -> None:
    now = datetime.now(timezone.utc)
    now_iso = (now - timedelta(hours=3)).isoformat()
    old_created_iso = (now - timedelta(days=90)).isoformat()
    seen_params: list[Any] = []

    class FakeHFSession:
        def get(self, url: str, params: Any = None, timeout: int = 15) -> _DummyResponse:
            seen_params.append((url, params))
            if "/api/models" in url:
                return _DummyResponse(
                    200,
                    [
                        {
                            "id": "deepseek-ai/DeepSeek-V4.2-Base",
                            "trendingScore": 85.0,
                            "likes": 420,
                            "downloads": 180000,
                            "pipeline_tag": "text-generation",
                            "library_name": "transformers",
                            "tags": ["transformers", "fp8", "arxiv:2612.11111", "region:us"],
                            "createdAt": now_iso,
                            "lastModified": now_iso,
                        },
                        {
                            # Old high-like model whose README was edited 1h ago: low trendingScore -> dropped by `or` gate
                            "id": "legacy-org/Old-Model-README-Edit",
                            "trendingScore": 0.2,
                            "likes": 15000,
                            "downloads": 500000,
                            "pipeline_tag": "text-generation",
                            "createdAt": old_created_iso,
                            "lastModified": (now - timedelta(hours=1)).isoformat(),
                        },
                        {
                            "id": "bartowski/LowTraction-GGUF",
                            "trendingScore": 3.0,
                            "likes": 12,
                            "downloads": 500,
                            "pipeline_tag": "text-generation",
                            "tags": ["gguf"],
                            "createdAt": now_iso,
                        },
                        {
                            # A copy that says so only in its model card
                            "id": "someone/Quiet-Repack",
                            "trendingScore": 3.0,
                            "likes": 12,
                            "pipeline_tag": "text-generation",
                            "tags": ["base_model:quantized:deepseek-ai/DeepSeek-V4.2-Base"],
                            "createdAt": now_iso,
                        },
                        {
                            # An own model of an uploader who also publishes copies
                            "id": "unsloth/Own-Reasoner-4B",
                            "trendingScore": 3.0,
                            "likes": 12,
                            "pipeline_tag": "text-generation",
                            "tags": ["base_model:finetune:Qwen/Qwen4-4B"],
                            "createdAt": now_iso,
                        },
                        {
                            "id": "unsloth/Viral-DeepSeek-GGUF",
                            "trendingScore": 35.0,
                            "likes": 180,
                            "downloads": 50000,
                            "pipeline_tag": "text-generation",
                            "tags": ["gguf"],
                            "createdAt": now_iso,
                        },
                    ],
                )
            if "/api/spaces" in url:
                return _DummyResponse(
                    200,
                    [
                        {
                            "id": "nvidia/FP4-Roofline-Explorer",
                            "trendingScore": 18.0,
                            "likes": 95,
                            "sdk": "gradio",
                            "tags": ["fp4", "blackwell"],
                            "createdAt": now_iso,
                        }
                    ],
                )
            return _DummyResponse(404)

    sigs, st = collect_hf_trending_models(FakeHFSession(), min_trending_score=1.0, min_likes=5)  # type: ignore[arg-type]
    assert st.status == "ok"
    assert len(sigs) == 4
    titles = [s.title for s in sigs]
    assert any("DeepSeek-V4.2-Base" in t for t in titles)
    assert any("Viral-DeepSeek-GGUF" in t for t in titles)
    assert any("FP4-Roofline-Explorer" in t for t in titles)
    assert not any("LowTraction-GGUF" in t or "Quiet-Repack" in t for t in titles)
    assert any("Own-Reasoner-4B" in t for t in titles)
    assert not any("Old-Model-README-Edit" in t for t in titles)
    # Spaces live under their own `hf_trending_spaces` platform key for clean within-platform baselines
    by_title = {s.title: s for s in sigs}
    assert by_title["HF Space nvidia/FP4-Roofline-Explorer"].platform == "hf_trending_spaces"
    assert get_platform_causal_layer("hf_trending_spaces") == "L1"
    # Confirm explicit expand[]=trendingScore parameter is sent to Hugging Face Hub API
    assert ("expand[]", "trendingScore") in seen_params[0][1]


def test_github_core_releases_filters_ci_tags_prereleases_allows_notable_llamacpp_and_stops_on_rate_limit() -> None:
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()
    old_iso = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()
    called_urls: list[str] = []

    class FakeGHRelSession:
        def get(
            self,
            url: str,
            params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            timeout: int = 12,
        ) -> _DummyResponse:
            called_urls.append(url)
            if "vllm-project/vllm" in url:
                return _DummyResponse(
                    200,
                    [
                        {
                            "tag_name": "v0.36.0",
                            "name": "v0.36.0 Disaggregated FP4 Serving",
                            "draft": False,
                            "prerelease": False,
                            "published_at": now_iso,
                            "html_url": "https://github.com/vllm-project/vllm/releases/tag/v0.36.0",
                            "body": "## Release\nCuts MoE latency by 38%.",
                            "reactions": {"total_count": 22},
                        },
                        {
                            "tag_name": "v0.36.0rc2",
                            "name": "v0.36.0rc2",
                            "draft": False,
                            "prerelease": False,
                            "published_at": now_iso,
                        },
                        {
                            "tag_name": "ciflow/xpu/209999",
                            "name": "CI build",
                            "draft": False,
                            "prerelease": False,
                            "published_at": now_iso,
                        },
                        {
                            # Rolling build tags follow the same rule in every repository
                            "tag_name": "b20001",
                            "name": "b20001 Faster FP4 prefill",
                            "draft": False,
                            "prerelease": False,
                            "published_at": now_iso,
                            "reactions": {"total_count": 9},
                        },
                        {
                            "tag_name": "v0.35.0",
                            "name": "Old release",
                            "draft": False,
                            "prerelease": False,
                            "published_at": old_iso,
                        },
                    ],
                )
            if "ggml-org/llama.cpp" in url:
                return _DummyResponse(
                    200,
                    [
                        {
                            "tag_name": "b13090",
                            "name": "b13090 Blackwell FP4 MatMul",
                            "draft": False,
                            "prerelease": False,
                            "published_at": now_iso,
                            "reactions": {"total_count": 12},
                        },
                        {
                            "tag_name": "b13089",
                            "name": "b13089 minor CI build",
                            "draft": False,
                            "prerelease": False,
                            "published_at": now_iso,
                            "reactions": {"total_count": 0},
                        },
                    ],
                )
            if "sgl-project/sglang" in url:
                return _DummyResponse(403, text="API rate limit exceeded")
            return _DummyResponse(200, [])

    sigs, st = collect_github_core_releases(
        FakeGHRelSession(),  # type: ignore[arg-type]
        repos=["vllm-project/vllm", "ggml-org/llama.cpp", "../../evil/repo", "sgl-project/sglang", "pytorch/pytorch"],
        lookback_days=7,
    )
    assert st.status == "ok"
    assert len(sigs) == 3
    assert all(s.platform == "github_releases" and s.comments == 0.0 for s in sigs)
    assert any("b20001" in s.title for s in sigs)
    assert any("v0.36.0" in s.title for s in sigs)
    assert any("b13090" in s.title for s in sigs)
    assert not any("b13089" in s.title for s in sigs)
    # Invalid slug skipped; loop stopped immediately after 403 rate limit (never hit pytorch)
    assert len(called_urls) == 3
    assert not any("pytorch" in u for u in called_urls)


def test_bluesky_public_feeds_extracts_external_urls_converts_at_uris_and_dedups_overlapping_posts() -> None:
    now = datetime.now(timezone.utc)
    pub_2h = (now - timedelta(hours=2)).isoformat()
    pub_20h = (now - timedelta(hours=20)).isoformat()

    class FakeBlueskyPublicSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 12) -> _DummyResponse:
            if "getPopularFeedGenerators" in url:
                return _DummyResponse(
                    200,
                    {
                        "feeds": [
                            {
                                "uri": "at://did:plc:anti123456/app.bsky.feed.generator/anti-ai",
                                "displayName": "Anti-AI Art Community",
                                "likeCount": 900,
                            },
                            {
                                "uri": "at://did:plc:abc123456/app.bsky.feed.generator/ai-ml",
                                "displayName": "AI & ML",
                                "likeCount": 420,
                            },
                            {
                                "uri": "at://did:plc:def123456/app.bsky.feed.generator/tech",
                                "displayName": "Tech Systems",
                                "likeCount": 310,
                            },
                        ]
                    },
                )
            if "app.bsky.feed.getFeed" in url:
                feed_uri = (params or {}).get("feed", "")
                if "ai-ml" in feed_uri:
                    return _DummyResponse(
                        200,
                        {
                            "feed": [
                                {
                                    "post": {
                                        "uri": "at://did:plc:u1/app.bsky.feed.post/3k111",
                                        "author": {"handle": "chiparch.bsky.social"},
                                        "record": {"text": "New HBM4 base-die paper!", "createdAt": pub_20h},
                                        "likeCount": 80,
                                        "replyCount": 12,
                                        "repostCount": 20,
                                        "quoteCount": 4,
                                        "embed": {
                                            "external": {
                                                "uri": "https://arxiv.org/abs/2612.11111?utm_source=bsky",
                                                "title": "Compute-in-HBM Base-Die Architecture",
                                            }
                                        },
                                    }
                                },
                                {
                                    "post": {
                                        "uri": "at://did:plc:u2/app.bsky.feed.post/3k222",
                                        "author": {"handle": "mleng.bsky.social"},
                                        "record": {"text": "FP4 kernel roofline notes", "createdAt": pub_2h},
                                        "likeCount": 35,
                                        "replyCount": 6,
                                        "repostCount": 8,
                                    }
                                },
                            ]
                        },
                    )
                # Second overlapping feed repeats the exact same post `3k111` (must NOT double-count!)
                return _DummyResponse(
                    200,
                    {
                        "feed": [
                            {
                                "post": {
                                    "uri": "at://did:plc:u1/app.bsky.feed.post/3k111",
                                    "author": {"handle": "chiparch.bsky.social"},
                                    "record": {"text": "New HBM4 base-die paper!", "createdAt": pub_20h},
                                    "likeCount": 80,
                                    "replyCount": 12,
                                    "repostCount": 20,
                                    "quoteCount": 4,
                                    "embed": {
                                        "external": {
                                            "uri": "https://arxiv.org/abs/2612.11111",
                                            "title": "Compute-in-HBM Base-Die Architecture",
                                        }
                                    },
                                }
                            }
                        ]
                    },
                )
            return _DummyResponse(404)

    sigs, st = collect_bluesky_public_feeds(
        FakeBlueskyPublicSession(),  # type: ignore[arg-type]
        discovery_queries=["ai"],
    )
    assert st.status == "ok"
    assert len(sigs) == 2
    by_url = {s.url: s for s in sigs}
    assert "https://arxiv.org/abs/2612.11111" in by_url
    assert by_url["https://arxiv.org/abs/2612.11111"].score == 80.0  # Not 160.0!
    assert "https://bsky.app/profile/mleng.bsky.social/post/3k222" in by_url
    assert all(s.platform == "bluesky" for s in sigs)


def test_mastodon_trending_links_dedups_federated_counts_and_rejects_ssrf_hosts() -> None:
    now = datetime.now(timezone.utc)
    pub_iso = (now - timedelta(hours=3)).isoformat()
    called_hosts: list[str] = []

    class FakeMastodonSession:
        def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 12) -> _DummyResponse:
            called_hosts.append(url)
            accts = "14" if "hachyderm" in url else "18"
            uses = "19" if "hachyderm" in url else "24"
            return _DummyResponse(
                200,
                [
                    {
                        "url": "https://arxiv.org/abs/2612.22222?utm_medium=social",
                        "title": "Silicon Photonics Co-Packaged Optics Switch",
                        "description": "Measured 1.1 pJ/bit optical interconnect.",
                        "provider_name": "arXiv",
                        "published_at": pub_iso,
                        "history": [{"day": str(int(now.timestamp())), "accounts": accts, "uses": uses}],
                    }
                ],
            )

    sigs, st = collect_mastodon_trending_links(
        FakeMastodonSession(),  # type: ignore[arg-type]
        instances=["hachyderm.io", "sigmoid.social", "127.0.0.1", "metadata.google.internal"],
        min_accounts=3,
    )
    assert st.status == "ok"
    assert len(called_hosts) == 2
    assert len(sigs) == 1
    assert sigs[0].platform == "mastodon"
    assert sigs[0].url == "https://arxiv.org/abs/2612.22222"
    # Federated counts use max() across instances rather than double-counting via sum
    assert sigs[0].score == 18.0
    assert sigs[0].shares == 24.0


def test_techmeme_clusters_extracts_lead_url_reaction_count_skips_sponsored_and_blocks_xxe() -> None:
    now = datetime.now(timezone.utc)
    pub_rfc = (now - timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    xml_body = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Techmeme</title>
<item>
  <title>TSMC CoWoS-L warpage caps 2027 AI GPU supply (Semiconductor Engineering)</title>
  <link>https://www.techmeme.com/261213/p10#a261213p10</link>
  <pubDate>{pub_rfc}</pubDate>
  <description><![CDATA[<p><a href="https://semiengineering.com/cowos-l-warpage?utm_source=tm">Semiconductor Engineering</a>:
  Discussion: <a href="https://www.techmeme.com/261213/p10">Techmeme</a>,
  <a href="https://trendforce.com/cowos-note">TrendForce</a>,
  <a href="https://servethehome.com/cowos-note">ServeTheHome</a></p>]]></description>
</item>
<item>
  <title>[SPONSORED] Enterprise Cloud Webinar Promo</title>
  <link>https://www.techmeme.com/261213/sp1</link>
  <pubDate>{pub_rfc}</pubDate>
  <description><![CDATA[<p><a href="https://vendor.example.com/webinar">Vendor</a></p>]]></description>
</item>
</channel></rss>"""

    class FakeTechmemeSession:
        def get(self, url: str, timeout: int = 15) -> _DummyResponse:
            return _DummyResponse(200, text=xml_body, content=xml_body.encode("utf-8"))

    sigs, st = collect_techmeme_clusters(FakeTechmemeSession())  # type: ignore[arg-type]
    assert st.status == "ok"
    assert len(sigs) == 1
    assert sigs[0].platform == "techmeme"
    assert sigs[0].url == "https://semiengineering.com/cowos-l-warpage"
    assert sigs[0].shares == 2.0  # TrendForce + ServeTheHome (ignoring techmeme.com internal link)
    assert sigs[0].comments == 0.0

    class XXESession:
        def get(self, url: str, timeout: int = 15) -> _DummyResponse:
            bad = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><rss/>'
            return _DummyResponse(200, content=bad)

    bad_sigs, bad_st = collect_techmeme_clusters(XXESession())  # type: ignore[arg-type]
    assert bad_sigs == []
    assert bad_st.status == "error"


def test_causal_layer_propagation_scoring_case_insensitive_artifacts_and_telegram_badge(tmp_path) -> None:
    """Cross-layer propagation (L1 -> L2 -> L3) must outrank same-layer 2-platform clusters,
    case-insensitive GitHub/HF paths must unify, and Telegram HTML must display layer badges."""
    assert get_platform_causal_layer("hf_trending_models") == "L1"
    assert get_platform_causal_layer("hf_trending_spaces") == "L1"
    assert get_platform_causal_layer("github_releases") == "L1"
    assert get_platform_causal_layer("bluesky") == "L2"
    assert get_platform_causal_layer("mastodon") == "L2"
    assert get_platform_causal_layer("techmeme") == "L3"
    assert _classify_propagation_stage(["L1", "L3"]) == "direct_media_wave"
    assert _classify_propagation_stage(["L1", "L2", "L3"]) == "full_propagation"

    assert _artifact_key("https://github.com/NVIDIA/TensorRT-LLM") == _artifact_key(
        "https://github.com/nvidia/tensorrt-llm/"
    )
    assert _artifact_key("https://huggingface.co/DeepSeek-AI/DeepSeek-V4") == _artifact_key(
        "https://huggingface.co/deepseek-ai/deepseek-v4"
    )

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    pub_iso = (now - timedelta(hours=2)).isoformat()

    # Same-layer (L2 + L2)
    same_layer = detect_external_trends(
        signals=[
            ExternalSignal(
                "sl1", "hacker_news", "HN", "https://semiengineering.com/opt-a",
                "Optical interconnect waveguide pitch limit analysis", "Optical waveguide",
                pub_iso, now_iso, score=25.0, age_hours=2.0,
            ),
            ExternalSignal(
                "sl2", "lobsters", "Lobste.rs", "https://chipsandcheese.com/opt-b",
                "Optical interconnect waveguide pitch limit review", "Optical waveguide",
                pub_iso, now_iso, score=25.0, age_hours=2.0,
            ),
        ],
        state_store=StateStore(str(tmp_path / "sl.db")),
        embedding_engine=None,
        top_n=5,
    )[0]

    # Cross-layer (L1 + L2)
    cross_layer = detect_external_trends(
        signals=[
            ExternalSignal(
                "cl1", "github_releases", "GitHub Core Releases",
                "https://github.com/sgl-project/sglang/releases/tag/v0.9.0",
                "sgl-project/sglang release v0.9.0 FP4 disaggregated kernel",
                "SGLang FP4 disaggregated kernel", pub_iso, now_iso, score=25.0, age_hours=2.0,
            ),
            ExternalSignal(
                "cl2", "hacker_news", "HN", "https://blog.example.com/sglang-v09",
                "Benchmarking sglang v0.9.0 FP4 disaggregated kernel throughput",
                "SGLang FP4 disaggregated kernel", pub_iso, now_iso, score=25.0, age_hours=2.0,
            ),
        ],
        state_store=StateStore(str(tmp_path / "cl.db")),
        embedding_engine=None,
        top_n=5,
    )[0]

    # Full 3-layer propagation (L1 + L2 + L3)
    full_prop = detect_external_trends(
        signals=[
            ExternalSignal(
                "fp1", "hf_trending_models", "HF Models",
                "https://huggingface.co/deepseek-ai/DeepSeek-V4.2",
                "HF Model deepseek-ai/DeepSeek-V4.2 FP8 kernel",
                "DeepSeek V4.2 FP8", pub_iso, now_iso, score=25.0, age_hours=2.0,
            ),
            ExternalSignal(
                "fp2", "bluesky", "Bluesky",
                "https://blog.example.com/deepseek-v42-bench",
                "DeepSeek V4.2 FP8 kernel benchmarks",
                "DeepSeek V4.2 FP8", pub_iso, now_iso, score=25.0, age_hours=2.0,
            ),
            ExternalSignal(
                "fp3", "techmeme", "Techmeme",
                "https://reuters.example.com/deepseek-v42-release",
                "DeepSeek V4.2 FP8 open-weight release analysis",
                "DeepSeek V4.2 FP8", pub_iso, now_iso, score=25.0, age_hours=2.0,
            ),
        ],
        state_store=StateStore(str(tmp_path / "fp.db")),
        embedding_engine=None,
        top_n=5,
    )[0]

    assert same_layer.causal_layers == ["L2"]
    assert same_layer.propagation_stage == "builder_debate"
    assert cross_layer.causal_layers == ["L1", "L2"]
    assert cross_layer.propagation_stage == "builder_wave"
    assert full_prop.causal_layers == ["L1", "L2", "L3"]
    assert full_prop.propagation_stage == "full_propagation"
    assert full_prop.trend_score > cross_layer.trend_score > same_layer.trend_score

    # Verify Telegram HTML renders the compact layer badge cleanly
    rendered = format_telegram_report_html(
        {
            "generated_at_utc": now_iso,
            "source_health": {},
            "output_1_external_trends": [full_prop.to_dict()],
            "output_2_database_viral_matches": {
                "has_viral_db_matches": "NO",
                "summary": "NO",
                "matched_database_items": [],
                "previral_standalone_picks": [],
            },
        },
        trigger_reason="test",
    )
    assert "<code>L1+L2+L3</code>" in rendered


def test_track2a_origin_accounting_for_phase1_platforms_and_retired_reddit_default(monkeypatch) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    monkeypatch.setenv("MASTODON_INSTANCES", "custom-ai.social,hachyderm.io")
    tm_item = BotDBItem(
        "ai_hardware", 1, "ai_hardware:1", "https://www.techmeme.com/261213/p10",
        "TSMC CoWoS-L warpage", "Techmeme", "rss", now_iso,
        "Packaging", "Warpage", "CoWoS-L", 8.8, "Caps yield.", "Thesis.", "",
    )
    gh_rel_item = BotDBItem(
        "ai_software_stack", 2, "ai_software_stack:2",
        "https://github.com/vllm-project/vllm/releases/tag/v0.36.0",
        "vLLM v0.36.0", "GitHub Releases", "github_release", now_iso,
        "Inference", "KV cache", "vLLM FP4", 9.0, "Faster decode.", "Thesis.", "",
    )
    hf_model_item = BotDBItem(
        "ai_software_stack", 3, "ai_software_stack:3",
        "https://huggingface.co/deepseek-ai/DeepSeek-V4.2",
        "DeepSeek-V4.2", "Hugging Face", "rss", now_iso,
        "Models", "Reasoning", "DeepSeek V4.2", 9.1, "Open weights.", "Thesis.", "",
    )
    hf_space_item = BotDBItem(
        "ai_software_stack", 4, "ai_software_stack:4",
        "https://huggingface.co/spaces/nvidia/FP4-Roofline-Explorer",
        "FP4-Roofline-Explorer", "Hugging Face", "rss", now_iso,
        "Models", "Roofline", "FP4", 8.9, "Interactive demo.", "Thesis.", "",
    )
    custom_masto_item = BotDBItem(
        "ai_software_stack", 5, "ai_software_stack:5",
        "https://custom-ai.social/@eng/12345",
        "Kernel thread", "Fediverse", "rss", now_iso,
        "Kernels", "FP4", "Triton", 8.5, "Notes.", "Thesis.", "",
    )
    assert _infer_db_origin_platform(tm_item) == "techmeme"
    assert _infer_db_origin_platform(gh_rel_item) == "github_releases"
    assert _infer_db_origin_platform(hf_model_item) == "hf_trending_models"
    assert _infer_db_origin_platform(hf_space_item) == "hf_trending_spaces"
    assert _infer_db_origin_platform(custom_masto_item) == "mastodon"

    # Single-platform github_releases echo is tagged self_echo rather than cross_source
    gh_cluster = ExternalTrendCluster(
        cluster_id="ext_gh_rel",
        label="vllm-project/vllm release v0.36.0",
        signals=[
            ExternalSignal(
                "ghr1", "github_releases", "GitHub Core Releases",
                "https://github.com/vllm-project/vllm/releases/tag/v0.36.0",
                "vllm-project/vllm release v0.36.0", "vLLM FP4 release",
                now_iso, now_iso, score=120.0, comments=0.0, age_hours=2.0,
            )
        ],
        platforms=["github_releases"],
        causal_layers=["L1"],
        propagation_stage="artifact_spark",
        trend_score=80.0,
        evidence_confidence=0.90,
        top_terms=["vllm", "fp4", "release"],
    )
    res = match_db_items_to_external_trends(
        external_trends=[gh_cluster],
        db_items=[gh_rel_item],
        embedding_engine=None,
        llm_client=None,
        min_match_utility=20.0,
    )
    assert res["matched_count"] == 1
    assert res["matched_database_items"][0]["corroboration_type"] == "self_echo"

    # Reddit collector stays disabled by default even if legacy env keys exist
    for flag in (
        "ENABLE_HF_TRENDING_MODELS_COLLECTOR",
        "ENABLE_HF_PAPERS_COLLECTOR",
        "ENABLE_GITHUB_COLLECTOR",
        "ENABLE_GITHUB_RELEASES_COLLECTOR",
        "ENABLE_HN_COLLECTOR",
        "ENABLE_LOBSTERS_COLLECTOR",
        "ENABLE_BLUESKY_PUBLIC_COLLECTOR",
        "ENABLE_MASTODON_COLLECTOR",
        "ENABLE_TECHMEME_COLLECTOR",
        "ENABLE_MARKET_ANOMALY_COLLECTOR",
        "ENABLE_POLYMARKET_COLLECTOR",
    ):
        monkeypatch.setenv(flag, "false")
    monkeypatch.delenv("ENABLE_REDDIT_COLLECTOR", raising=False)
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)

    _, statuses = collect_all_external_signals()
    by_name = {s.collector: s for s in statuses}
    assert by_name["reddit"].enabled is False
    assert by_name["reddit"].status == "disabled"
    assert by_name["x_twitter"].status == "skipped_no_credentials"
