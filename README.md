# Tech Trend Researcher

Multi-database trend researcher, cross-matcher, and pre-viral X/Twitter intelligence engine built to pair with your three upstream bots:

1. **`jijiji88888/ai-hardware-bot`** (`agi_hardware_trends.db` / `agi_hardware_trends2.db`)
2. **`ajsfgu9/frontier-deeptech-bot`** (`frontier_deeptech_trends.db`)
3. **`ajsfgu9/ai-software-stack-quantum-bot`** (`ai_stack_trends.db`)

## Architecture (Zero Circular Leakage + First-Mover X Coverage)

1. **Strictly External Live Trend Collectors (`src/external_collectors.py`)**:
   - Collects **only external** live developer/tech momentum — never mixes your internal bot databases into trend discovery:
     - **Hacker News (Algolia `search_by_date`)**: Combines general surging stories with single-term domain-targeted queries (`HN_DOMAIN_QUERIES`, `HN_DOMAIN_MIN_POINTS=5`) so vertical semiconductor/AI/deep-tech discussions are captured before frontpage saturation.
     - **GitHub Velocity (`search/repositories`)**: Recently created high-traction repos (`created:>14d`) with snapshot-to-snapshot star deltas tracked in SQLite (supports optional `GITHUB_TOKEN`).
     - **Hugging Face Daily Papers (`/api/daily_papers`)**: Live AI/ML/systems paper upvotes and discussions.
     - **Lobste.rs (`/hottest.json`)**: High-signal engineering and systems discussions.
     - **Optional Authenticated Social Collectors**: Bluesky (PDS auth, labeled `bluesky`), Reddit (OAuth `client_credentials`), and X API v2 (`X_BEARER_TOKEN`). Disabled cleanly when credentials are unset — zero silent HTTP 403 failures or mislabeled platforms.
2. **Read-Only Multi-DB Bridge (`src/db_bridge.py`, `src/time_utils.py`)**:
   - Reads all 3 bot SQLite databases across schema variants (`hardware_domain`/`stack_layer`, `ai_revolution_thesis`/`ai_stack_thesis`) and parses heterogeneous RFC 2822 RSS, ISO-8601, scraped web, and Unix timestamps into UTC.
   - Works directly with the 3 bots' existing **Docker named volumes** mounted `:ro` — you do **not** need to convert the 3 bots to bind mounts. When a `:ro` mount or cross-UID permission blocks SQLite WAL `-shm` writes, `db_bridge.py` automatically snapshots `.db` + `.db-wal` into a private `/tmp` directory with retry logic so the bot volumes are never touched.
3. **Order-Independent UPGMA Clustering, Scale-Invariant Velocity & Dual-Provider Embeddings (`src/similarity.py`, `src/trend_detector.py`)**:
   - Clusters external signals using **Average-Linkage Agglomerative Clustering (UPGMA)** so merging depends strictly on pairwise cosine similarity rather than arrival speed or platform volume.
   - Normalizes engagement velocity, intensity, cluster-lead selection, and snapshot acceleration **relative to each platform's own percentile and median rate**, preventing raw Hacker News scales from crowding out Hugging Face Daily Papers or Lobste.rs.
   - Supports **dual-provider dense embeddings** (`EMBEDDING_PROVIDER=gemini|openrouter|none` + optional `EMBEDDING_FALLBACK_PROVIDER`) cached in SQLite (`embedding_cache`) for both external signals and DB items, reusing L2-normalized cluster centroids directly in Track 2A to eliminate redundant embedding calls, with transparent fallback to **sparse TF-IDF + Szymkiewicz–Simpson overlap**.
   - Keeps a wider external cluster pool (`MATCH_TOP_N_TRENDS=60`) for DB matching while displaying the top `TOP_N_TRENDS=12` in Output 1.
4. **Two-Track Output 2 (`src/matcher.py`, `src/previral_x.py`, `src/llm_client.py`)**:
   - **Track 2A (Trend-Jacking Matches — Direct + Adjacent)**: Cross-compares all 3 bot DBs strictly against external trends (`Output 1` -> `Output 2A`), letting the LLM verify both direct and second-order/adjacent causal links and draft contrarian root hooks + sniper reply/quote-tweet angles (zero external URLs in root posts).
   - **Track 2B (X-Native Pre-Viral Engine — Strict <=72h Fail-Closed)**:
     - **Strict 72h Freshness Gate (`src/time_utils.py`)**: Parses RFC 2822 RSS dates, ISO-8601, scraped dates, and Unix timestamps; fails **closed** on unparseable/missing timestamps; rejects stale `published_at` even when `created_at` is today; catches old scraped URLs (`/YYYY/MM/DD/`, `arxiv.org/abs/YYMM.*`) stamped with `utc_now()`.
     - **X 2026 Phoenix Expected Engagement Scoring (`xai-org/x-algorithm`)**: Models reply/quote polarity (`reply = +5`, mutual-follow `+20`, `quote = +5`), copy-link/DM & dwell quantitative density (`share_via_copy_link = +20`, `share_via_dm = +5`, full-read dwell), out-of-network X cashtag/entity liquidity bridges (`$NVDA`, `$TSM`, `$ASML`, etc.), and PR-fluff negative-feedback penalties (`not_interested = -53.07`, `mute = -58.8`).
     - **Quantitative Pre-Viral Alpha**: Combines source information asymmetry (primary papers/releases vs. mainstream media), multi-source/cross-bot convergence (`<72h`), corpus surprise/novelty against the 14-day DB archive, Goldilocks adjacency to active Output 1 waves, 24h half-life exponential freshness decay, and SQLite cooldown rotation (`PREVIRAL_COOLDOWN_HOURS=24`).
     - **Calibrated X-Native LLM Synthesis & Blending**: Feeds quantitative telemetry into a single batched anti-slop X strategist LLM call, blends final rankings (`0.60 * LLM + 0.40 * Quant`), and outputs archetype, cashtags, format, zero-URL root hook, sniper reply, visual spec, and a 2-hour cold-start launch playbook.
5. **Resilient Daemon & HTML-Escaped Telegram Delivery (`src/autonomous_daemon.py`, `src/telegram_notifier.py`)**:
   - Watches all 3 bot DBs via lightweight `os.stat()` pre-checks before reading SQLite watermarks, isolates exceptions per cycle, handles `SIGTERM`/`SIGINT`, and sends HTML-escaped Telegram digests (Part 1 + Part 2A + Part 2B) + JSON/Markdown attachments.

## Docker Deployment (Alongside Your 3 Existing Bots)

You do **not** need to modify your 3 bots to use bind mounts.

1. Find the exact Docker named volume names created by your 3 bots:
   ```bash
   docker volume ls | grep bot-data
   ```
2. Copy `.env.example` to `.env`, set `HARDWARE_BOT_VOLUME`, `DEEPTECH_BOT_VOLUME`, `SOFTWARE_BOT_VOLUME`, your LLM/embedding keys (`OPENROUTER_API_KEY` and/or `GEMINI_API_KEY`), and your Telegram credentials:
   ```bash
   cp .env.example .env
   nano .env
   ```
3. Build and start:
   ```bash
   docker compose up -d --build
   docker compose logs -f
   ```

## Local Testing

```bash
pip install -r requirements.txt
pytest -v
python -m src.researcher --once --no-llm
```
