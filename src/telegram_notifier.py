"""HTML-escaped Telegram notifier with full ranked digests, clean delta updates, chunking, retries, and secret redaction."""

from __future__ import annotations

import html
import io
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from src.http_client import build_http_session
from src.security_utils import is_safe_http_url, redact_secrets, strip_html

log = logging.getLogger(__name__)

TELEGRAM_MAX_MSG_LEN = 3900
TELEGRAM_MAX_TRENDS = 8
TELEGRAM_MAX_MATCHES = 6
TELEGRAM_MAX_FAILURES = 8


def _esc(value: Any) -> str:
    return html.escape(str(value or ""), quote=False)


def _truncate(value: Any, max_len: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_len:
        return text
    if max_len <= 1:
        return text[:max_len]
    return text[: max_len - 1].rstrip() + "…"


def _brief_overview(*candidates: Any, max_len: int = 120) -> str:
    for candidate in candidates:
        text = " ".join(str(candidate or "").split())
        if text:
            return _truncate(text, max_len)
    return ""


def _safe_html_link(url: str, label_escaped: str) -> str:
    if is_safe_http_url(url):
        return f'<a href="{html.escape(url, quote=True)}">{label_escaped}</a>'
    return label_escaped


def _render_trend_lines(rank: int, tr: dict[str, Any], *, prefix: str = "") -> list[str]:
    platforms = ", ".join(tr.get("platforms", []))
    layers = "+".join(tr.get("causal_layers") or [])
    layer_part = f" | <code>{_esc(layers)}</code>" if layers else ""
    analysis = tr.get("llm_analysis") or {}
    summary = _truncate(str(analysis.get("summary") or ""), 120)
    lead_url = ""
    sources = tr.get("sources") or []
    if sources and sources[0].get("url"):
        lead_url = str(sources[0]["url"])

    label_text = _esc(_truncate(tr.get("label", "Trend"), 100))
    title_html = _safe_html_link(lead_url, label_text)
    conf_val = tr.get("evidence_confidence")
    conf_part = (
        f" | Conf: <code>{conf_val:.2f}</code>"
        if isinstance(conf_val, (int, float))
        else ""
    )
    z_part = (
        f" | z=<code>{tr['avg_velocity_z']:+.2f}</code>"
        if tr.get("avg_velocity_z") is not None
        else ""
    )
    out = [
        f"{prefix}<b>#{rank:02d}. {title_html}</b>\n"
        f"• Score: <code>{tr.get('trend_score', 0):.1f}</code>{conf_part}{layer_part} | "
        f"Rate: <code>{tr.get('max_engagement_rate_per_hour', 0):.1f}/hr</code>{z_part} | "
        f"<code>{_esc(platforms)}</code> ({tr.get('signal_count', 0)})"
    ]
    if summary:
        out.append(f"• {_esc(summary)}")
    out.append("")
    return out


def _render_track2a_match_lines(m: dict[str, Any], *, rank: int | None = None, icon: str = "🎯") -> list[str]:
    url = str(m.get("url") or "")
    title = _esc(_truncate(str(m.get("title") or ""), 95))
    title_link = _safe_html_link(url, title)
    mtype = str(m.get("match_type") or "direct").upper()
    corr = str(m.get("corroboration_type") or "cross_source")
    util_val = m.get("match_utility_score")
    util_part = (
        f"Utility: <code>{util_val:.1f}</code> | "
        if isinstance(util_val, (int, float)) and util_val > 0
        else ""
    )
    rank_part = f"#{rank:02d} " if rank is not None else ""
    out = [
        f"{icon} <b>{rank_part}[{_esc(m.get('bot_name'))} #{m.get('db_item_id')} | {_esc(mtype)}] {title_link}</b>\n"
        f"• {util_part}Match: <code>{m.get('combined_match_score', 0):.1f}%</code> | "
        f"<code>{_esc(corr)}</code> | "
        f"Rel: <code>{m.get('db_relevance_score', 0):.1f}</code>\n"
        f"• Trend: <code>{_esc(_truncate(str(m.get('matched_trend_label') or ''), 80))}</code>"
    ]
    overview = _brief_overview(
        m.get("why_it_matters"),
        m.get("bottleneck_addressed"),
        m.get("specific_tech"),
        max_len=120,
    )
    if overview:
        out.append(f"• {_esc(overview)}")
    out.append("")
    return out


def _render_catalyst_lines(cm: dict[str, Any]) -> list[str]:
    url = str(cm.get("url") or "")
    title = _esc(_truncate(str(cm.get("title") or ""), 95))
    title_link = _safe_html_link(url, title)
    metric = _esc(str(cm.get("catalyst_metric") or ""))
    age_v = cm.get("published_age_hours")
    age_part = f" | <code>{age_v:.0f}h</code>" if isinstance(age_v, (int, float)) else ""
    out = [
        f"⚡ <b>[{metric}] {title_link}</b>\n"
        f"• Score: <code>{cm.get('context_score', 0):.1f}</code> | "
        f"<code>{_esc(cm.get('bot_name'))} #{cm.get('db_item_id')}</code>{age_part}"
    ]
    overview = _brief_overview(cm.get("why_it_matters"), cm.get("bottleneck_addressed"), max_len=120)
    if overview:
        out.append(f"• {_esc(overview)}")
    out.append("")
    return out


def _render_llm_failure_lines(fail: dict[str, Any], picked_in_2b: set[Any]) -> list[str]:
    url = str(fail.get("url") or "")
    title = _esc(_truncate(str(fail.get("title") or ""), 90))
    title_link = _safe_html_link(url, title)
    track = _esc(str(fail.get("track") or "LLM Verify"))
    bot = _esc(str(fail.get("bot_name") or "db"))
    item_id = _esc(str(fail.get("db_item_id") or "?"))
    target = _esc(_truncate(str(fail.get("target_label") or ""), 75))
    attempts = int(fail.get("attempts") or 0)
    err = _esc(_truncate(redact_secrets(str(fail.get("error") or "LLM unavailable")), 110))
    out = [
        f"🛑 <b>[{track} | {bot} #{item_id}] {title_link}</b>\n"
        f"• Target: <code>{target}</code> | Retries: <code>{attempts}</code>\n"
        f"• Reason: <code>{err}</code>"
    ]
    if fail.get("url") in picked_in_2b:
        out.append("• Held out of this track only: Part 2B scored it separately and lists it below")
    out.append("")
    return out


def _render_previral_lines(p: dict[str, Any], *, llm_in_use: bool) -> list[str]:
    url = str(p.get("url") or "")
    title = _esc(_truncate(str(p.get("title") or ""), 95))
    title_link = _safe_html_link(url, title)
    age_val = p.get("published_age_hours")
    age_part = f" | <code>{age_val:.0f}h</code>" if isinstance(age_val, (int, float)) else ""
    quant_val = p.get("quant_previral_score")
    quant_part = (
        f" (Quant: <code>{quant_val:.1f}</code>)"
        if isinstance(quant_val, (int, float)) and quant_val > 0
        else ""
    )
    unchecked = " | ⚠️ LLM down, not checked" if llm_in_use and p.get("scoring_mode") == "deterministic" else ""
    out = [
        f"🚀 <b>[{_esc(p.get('bot_name'))} #{p.get('db_item_id')}] {title_link}</b>\n"
        f"• X Score: <code>{p.get('x_virality_score', 0):.1f}</code>{quant_part}{age_part}{unchecked}"
    ]
    overview = _brief_overview(
        p.get("why_it_matters"),
        p.get("bottleneck_addressed"),
        p.get("specific_tech"),
        ", ".join(p.get("virality_drivers") or []),
        max_len=120,
    )
    if overview:
        out.append(f"• {_esc(overview)}")
    out.append("")
    return out


def _render_convergence_lines(cc: dict[str, Any]) -> list[str]:
    lead_url = str(cc.get("lead_url") or "")
    label = _esc(_truncate(str(cc.get("label") or ""), 95))
    title_link = _safe_html_link(lead_url, label)
    stage_tag = "CONFIRMED" if cc.get("already_in_output1") else "EARLY"
    pubs = _esc(", ".join(cc.get("publishers") or [])[:70])
    out = [
        f"🧩 <b>[{stage_tag} | {cc.get('independent_publishers', 0)} venues] {title_link}</b>\n"
        f"• Score: <code>{cc.get('convergence_score', 0):.1f}</code> | "
        f"<code>{cc.get('newest_age_hours', 0):.0f}h</code> | <code>{pubs}</code>"
    ]
    overview = _brief_overview(cc.get("lead_why_it_matters"), max_len=120)
    if overview:
        out.append(f"• {_esc(overview)}")
    out.append("")
    return out


def format_telegram_report_html(payload: dict[str, Any], trigger_reason: str = "scheduled") -> str:
    """Format the full ranked digest (Part 1 + Part 2A/Catalyst + Part 2B + Part 2C) as valid Telegram HTML."""
    gen_at = _esc(payload.get("generated_at_utc", datetime.now(timezone.utc).isoformat()))
    out1 = payload.get("output_1_external_trends", [])
    out2 = payload.get("output_2_database_viral_matches", {})
    health = payload.get("source_health", {})

    ext_summary = ", ".join(
        f"{c.get('collector')}={c.get('items_collected')}({c.get('status')})"
        for c in health.get("external_collectors", [])
        if c.get("enabled")
    )
    db_summary = ", ".join(
        f"{name}={info.get('loaded_items')}({info.get('status')})"
        for name, info in (health.get("bot_databases") or {}).items()
    )

    lines = [
        f"📡 <b>TECH TREND RESEARCHER — FULL RANKED DIGEST</b> (<code>{_esc(trigger_reason)}</code>)",
        f"🕒 <code>{gen_at}</code>",
        f"📊 <b>External:</b> <code>{_esc(ext_summary or 'none')}</code>",
        f"🗄 <b>Bot DBs:</b> <code>{_esc(db_summary or 'none')}</code>",
        "",
        "━━━━━━━━━━━━━━━━━━━━",
        "🔥 <b>PART 1: LIVE EXTERNAL TRENDS (RANKED)</b>",
        "━━━━━━━━━━━━━━━━━━━━",
    ]

    if not out1:
        lines.append("<i>No live external trends collected in this window.</i>")
    else:
        for idx, tr in enumerate(out1[:TELEGRAM_MAX_TRENDS], start=1):
            lines.extend(_render_trend_lines(idx, tr))

    matches = out2.get("matched_database_items") or []
    lines.extend(
        [
            "━━━━━━━━━━━━━━━━━━━━",
            "🧬 <b>PART 2A: LIVE TREND × BOT DB MATCHES (RANKED)</b>",
            "━━━━━━━━━━━━━━━━━━━━",
            f"• <b>Status:</b> <b>{_esc(out2.get('has_viral_db_matches', 'NO'))}</b>",
            f"• <b>Summary:</b> {_esc(out2.get('summary', ''))}",
            "",
        ]
    )

    if out2.get("has_viral_db_matches") == "YES":
        ranks = out2.get("telegram_digest_ranks") or range(1, len(matches) + 1)
        for rank in ranks[:TELEGRAM_MAX_MATCHES]:
            lines.extend(_render_track2a_match_lines(matches[rank - 1], rank=rank))
        if len(matches) > TELEGRAM_MAX_MATCHES:
            lines.append(
                f"<i>…and {len(matches) - TELEGRAM_MAX_MATCHES} more active match(es): next in turn, "
                "and in the JSON/Markdown report.</i>"
            )
            lines.append("")

    catalyst_matches = out2.get("catalyst_context_matches") or []
    if catalyst_matches:
        lines.append("📈 <b>MARKET / POLYMARKET CATALYST CONTEXT</b>")
        for cm in catalyst_matches[:5]:
            lines.extend(_render_catalyst_lines(cm))

    llm_failures = out2.get("llm_verification_failures") or []
    if llm_failures:
        lines.extend(
            [
                "━━━━━━━━━━━━━━━━━━━━",
                "⚠️ <b>LLM VERIFICATION FAILURES (HELD — NOT AUTO-PUBLISHED)</b>",
                "━━━━━━━━━━━━━━━━━━━━",
                f"• <b>Held Count:</b> <code>{len(llm_failures)}</code> candidate(s) failed LLM verification after retries and were neither auto-published nor silently dropped:",
                "",
            ]
        )
        picked_in_2b = {p.get("url") for p in out2.get("previral_standalone_picks") or []}
        for fail in llm_failures[:TELEGRAM_MAX_FAILURES]:
            lines.extend(_render_llm_failure_lines(fail, picked_in_2b))
        if len(llm_failures) > TELEGRAM_MAX_FAILURES:
            lines.append(f"<i>…and {len(llm_failures) - TELEGRAM_MAX_FAILURES} more held verification failure(s) in JSON/Markdown report.</i>")
            lines.append("")

    previral_picks = out2.get("previral_standalone_picks") or []
    lines.extend(
        [
            "━━━━━━━━━━━━━━━━━━━━",
            "⚡ <b>PART 2B: PRE-VIRAL X PICKS (&lt;=72h)</b>",
            "━━━━━━━━━━━━━━━━━━━━",
        ]
    )
    if not previral_picks:
        lines.append("<i>No fresh (&lt;=72h) pre-viral X tech picks above threshold in this window.</i>")
    else:
        llm_in_use = not str(payload.get("llm_chain") or "none").startswith("none")
        for p in previral_picks[:4]:
            lines.extend(_render_previral_lines(p, llm_in_use=llm_in_use))

    conv_clusters = out2.get("specialist_convergence") or []
    if conv_clusters:
        lines.extend(
            [
                "━━━━━━━━━━━━━━━━━━━━",
                "🔬 <b>PART 2C: SPECIALIST CONVERGENCE (&lt;=48h)</b>",
                "━━━━━━━━━━━━━━━━━━━━",
            ]
        )
        for cc in conv_clusters[:5]:
            lines.extend(_render_convergence_lines(cc))

    return "\n".join(lines).strip()


def format_telegram_delta_html(
    *,
    generated_at_utc: str,
    trigger_reason: str = "scheduled",
    llm_chain: str = "none",
    new_output1: list[tuple[int, dict[str, Any]]] | None = None,
    new_track2a: list[tuple[int, dict[str, Any]]] | None = None,
    new_catalysts: list[dict[str, Any]] | None = None,
    new_previral: list[dict[str, Any]] | None = None,
    new_convergence: list[dict[str, Any]] | None = None,
    new_llm_failures: list[dict[str, Any]] | None = None,
    full_digest_interval_hours: float = 3.0,
) -> str:
    """Format a clean, compact delta Telegram alert listing ONLY what the reader has not been shown yet."""
    out1_added = (new_output1 or [])[:TELEGRAM_MAX_TRENDS]
    t2a_added = (new_track2a or [])[:TELEGRAM_MAX_MATCHES]
    cat_added = new_catalysts or []
    pv_added = new_previral or []
    conv_added = new_convergence or []
    fail_added = (new_llm_failures or [])[:TELEGRAM_MAX_FAILURES]
    t2a_waiting = len(new_track2a or []) - len(t2a_added)
    fail_waiting = len(new_llm_failures or []) - len(fail_added)

    total_added = (
        len(out1_added) + len(t2a_added) + len(cat_added) + len(pv_added) + len(conv_added) + len(fail_added)
    )
    lines = [
        f"🆕 <b>NEW SIGNALS UPDATE</b> (<code>{_esc(trigger_reason)}</code>)",
        f"🕒 <code>{_esc(generated_at_utc)}</code> | <b>Added:</b> <code>{total_added}</code>",
        "",
    ]

    if out1_added:
        lines.extend(
            [
                "🔥 <b>NEW IN PART 1 (LIVE TRENDS)</b>",
                "",
            ]
        )
        for rank, tr in out1_added:
            lines.extend(_render_trend_lines(rank, tr, prefix="🆕 "))

    if t2a_added:
        lines.extend(
            [
                "🧬 <b>NEW IN PART 2A (TREND × BOT DB MATCHES)</b>",
                "",
            ]
        )
        for rank, m in t2a_added:
            lines.extend(_render_track2a_match_lines(m, rank=rank, icon="🆕"))
        if t2a_waiting:
            lines.append(f"<i>…and {t2a_waiting} more new match(es) follow in the next update.</i>")
            lines.append("")

    if cat_added:
        lines.append("📈 <b>NEW MARKET / POLYMARKET CATALYST CONTEXT</b>")
        for cm in cat_added[:5]:
            lines.extend(_render_catalyst_lines(cm))

    if fail_added:
        lines.extend(
            [
                "⚠️ <b>NEW LLM VERIFICATION FAILURES (HELD)</b>",
                "",
            ]
        )
        picked_in_2b = {p.get("url") for p in pv_added}
        for fail in fail_added:
            lines.extend(_render_llm_failure_lines(fail, picked_in_2b))
        if fail_waiting:
            lines.append(f"<i>…and {fail_waiting} more held verification failure(s) follow in the next update.</i>")
            lines.append("")

    if pv_added:
        lines.extend(
            [
                "⚡ <b>NEW PART 2B: PRE-VIRAL X PICKS (&lt;=72h)</b>",
                "",
            ]
        )
        llm_in_use = not str(llm_chain or "none").startswith("none")
        for p in pv_added[:4]:
            lines.extend(_render_previral_lines(p, llm_in_use=llm_in_use))

    if conv_added:
        lines.extend(
            [
                "🔬 <b>NEW PART 2C: SPECIALIST CONVERGENCE (&lt;=48h)</b>",
                "",
            ]
        )
        for cc in conv_added[:5]:
            lines.extend(_render_convergence_lines(cc))

    if full_digest_interval_hours > 0:
        cadence_str = (
            f"{int(full_digest_interval_hours)}h"
            if float(full_digest_interval_hours).is_integer()
            else f"{full_digest_interval_hours:.1f}h"
        )
        lines.append(f"<i>Full ranked leaderboard refreshes every {cadence_str}.</i>")

    return "\n".join(lines).strip()


def _chunk_html_lines(text: str, max_len: int = TELEGRAM_MAX_MSG_LEN) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and buf:
            chunks.append("".join(buf).rstrip())
            buf = [line]
            cur_len = len(line)
        else:
            buf.append(line)
            cur_len += len(line)
    if buf:
        chunks.append("".join(buf).rstrip())
    return chunks


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    html_text: str,
    session: Any | None = None,
) -> bool:
    if not bot_token or not chat_id:
        log.info("Telegram credentials not configured; skipping Telegram message.")
        return False

    http = session or build_http_session()
    api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    all_ok = True

    for chunk in _chunk_html_lines(html_text):
        try:
            resp = http.post(
                api_url,
                json={
                    "chat_id": chat_id,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            if resp.status_code == 400:
                # Rejected formatting would fail the same way in every cycle, so send this part as plain text.
                resp = http.post(
                    api_url,
                    json={
                        "chat_id": chat_id,
                        "text": strip_html(chunk)[:TELEGRAM_MAX_MSG_LEN],
                        "disable_web_page_preview": True,
                    },
                    timeout=20,
                )
            if not resp.ok:
                log.warning(
                    "Telegram sendMessage HTTP %s: %s",
                    resp.status_code,
                    redact_secrets(resp.text[:200], extra_secrets=(bot_token,)),
                )
                all_ok = False
        except Exception as exc:
            log.warning(
                "Telegram sendMessage failed: %s",
                redact_secrets(exc, extra_secrets=(bot_token,)),
            )
            all_ok = False

    return all_ok


def send_telegram_document(
    bot_token: str,
    chat_id: str,
    filename: str,
    content_str: str,
    caption: str = "",
    session: Any | None = None,
) -> bool:
    if not bot_token or not chat_id:
        return False

    http = session or build_http_session()
    api_url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
    bio = io.BytesIO(content_str.encode("utf-8"))
    bio.name = filename

    try:
        resp = http.post(
            api_url,
            data={"chat_id": chat_id, "caption": caption[:1000]},
            files={"document": (filename, bio)},
            timeout=30,
        )
        if not resp.ok:
            log.warning(
                "Telegram sendDocument HTTP %s: %s",
                resp.status_code,
                redact_secrets(resp.text[:200], extra_secrets=(bot_token,)),
            )
            return False
        return True
    except Exception as exc:
        log.warning(
            "Telegram sendDocument failed (%s): %s",
            filename,
            redact_secrets(exc, extra_secrets=(bot_token,)),
        )
        return False


def telegram_target(bot_token: str | None = None, chat_id: str | None = None) -> tuple[str, str] | None:
    """Return `(token, chat)` when digests should go to Telegram, else `None`."""
    enabled = os.getenv("ENABLE_TELEGRAM_NOTIFY", "true").strip().lower() in ("1", "true", "yes", "on")
    if not enabled and bot_token is None:
        return None
    token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    target_chat = (chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    return (token, target_chat) if token and target_chat else None


def send_delta_update_to_telegram(
    delta_html: str,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
    session: Any | None = None,
) -> bool:
    """Deliver a clean delta notification without re-uploading full digest attachments."""
    target = telegram_target(bot_token, chat_id)
    if target is None:
        log.info("Telegram delivery is off or TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID is not set; skipping delta.")
        return False
    token, target_chat = target
    return send_telegram_message(token, target_chat, delta_html, session=session)


def duplicate_output_to_telegram(
    payload: dict[str, Any],
    dashboard_md: str,
    trigger_reason: str = "scheduled",
    bot_token: str | None = None,
    chat_id: str | None = None,
    send_documents: bool | None = None,
    session: Any | None = None,
) -> bool:
    target = telegram_target(bot_token, chat_id)
    if target is None:
        log.info("Telegram delivery is off or TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID is not set; skipping.")
        return False
    token, target_chat = target

    if send_documents is None:
        send_documents = os.getenv("SEND_TELEGRAM_DOCUMENTS", "true").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    report_html = format_telegram_report_html(payload, trigger_reason=trigger_reason)
    msg_ok = send_telegram_message(token, target_chat, report_html, session=session)

    if send_documents:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        send_telegram_document(
            token,
            target_chat,
            f"dashboard_{ts}.md",
            dashboard_md,
            caption=f"Tech Trend Dashboard ({trigger_reason})",
            session=session,
        )
        send_telegram_document(
            token,
            target_chat,
            f"trend_report_{ts}.json",
            json.dumps(payload, indent=2, ensure_ascii=False),
            caption=f"Tech Trend JSON ({trigger_reason})",
            session=session,
        )

    return msg_ok
