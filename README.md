# Tech Trend Researcher

Multi-database trend researcher, cross-matcher, and pre-viral X/Twitter intelligence engine built to pair with your three upstream bots:

1. **`jijiji88888/ai-hardware-bot`** (`agi_hardware_trends.db` / `agi_hardware_trends2.db`)
2. **`ajsfgu9/frontier-deeptech-bot`** (`frontier_deeptech_trends.db`)
3. **`ajsfgu9/ai-software-stack-quantum-bot`** (`ai_stack_trends.db`)

## Architecture (Zero Circular Leakage + First-Mover X Coverage)

1. **Strictly External Live Trend Collectors (`src/external_collectors.py`)**:
   - Collects **only external** live developer/tech momentum — never mixes your internal bot databases into trend discovery:
     - **Hacker News (Algolia `search_by_date`)**: Combines general surging stories with single-term domain-targeted queries (`HN_DOMAIN_QUERIES`, `HN_DOMAIN_MIN_POINTS=5`) so vertical semiconductor/AI/deep-tech discussions are captured before frontpage saturation — with zero hardcoded platform bans.
     - **GitHub Velocity (`search/repositories`)**: Recently created high-traction repos (`created:>14d`) with snapshot-to-snapshot star deltas tracked in SQLite (supports optional `GITHUB_TOKEN`).
     - **Hugging Face Daily Papers (`/api/daily_papers`)**: Live AI/ML/systems paper upvotes and discussions.
     - **Lobste.rs (`/hottest.json`)**: High-signal engineering and systems discussions.
     - **Optional Authenticated Social Collectors**: Bluesky (PDS auth, labeled `bluesky`), Reddit (OAuth `client_credentials`), and X API v2 (`X_BEARER_TOKEN`). Disabled cleanly when credentials are unset — zero silent HTTP 403 failures or mislabeled platforms.
2. **Read-Only Multi-DB Bridge (`src/db_bridge.py`, `src/time_utils.py`)**:
   - Reads all 3 bot SQLite databases across schema variants (`hardware_domain`/`stack_layer`, `ai_revolution_thesis`/`ai_stack_thesis`) and parses heterogeneous timestamps (RFC 2822 RSS `pubDate`, ISO-8601, scraped human dates, Unix epochs) into UTC.
   - Works directly with the 3 bots' existing **Docker named volumes** mounted `:ro` — you do **not** need to convert the 3 bots to bind mounts. When a `:ro` mount or cross-UID permission blocks SQLite WAL `-shm` writes, `db_bridge.py` automatically snapshots `.db` + `.db-wal` into a private `/tmp` directory with retry logic so the bot volumes are never touched.
3. **Order-Independent UPGMA Clustering, Empirical-Bayes Evidence Confidence & Dual-Provider Embeddings (`src/similarity.py`, `src/trend_detector.py`)**:
   - Clusters external signals using **Average-Linkage Agglomerative Clustering (UPGMA)** so merging depends strictly on pairwise cosine similarity rather than arrival speed or platform volume.
   - Normalizes engagement velocity, intensity, cluster-lead selection, and snapshot acceleration **relative to each platform's own percentile and median rate**, then applies **Empirical-Bayes Noisy-OR Evidence Confidence** (`C = 1 - prod(1 - c_i)`) and independent domain breadth — automatically shrinking low-traction single-post flukes while allowing genuine single-platform breakouts (such as an HN-first exclusive surge) to score high without hard platform restrictions.
   - Supports **dual-provider dense embeddings** (`EMBEDDING_PROVIDER=gemini|openrouter|none` + optional `EMBEDDING_FALLBACK_PROVIDER`) cached in SQLite (`embedding_cache`) for both external signals and DB items, reusing L2-normalized cluster centroids directly in Track 2A to eliminate redundant embedding calls, with transparent fallback to **sparse TF-IDF + Szymkiewicz–Simpson overlap**.
   - Keeps a wider external cluster pool (`MATCH_TOP_N_TRENDS=60`) for DB matching while displaying the top `TOP_N_TRENDS=12` in Output 1.
4. **Two-Track Output 2 (`src/matcher.py`, `src/previral_x.py`, `src/llm_client.py`)**:
   - **Track 2A (Utility-First, Information-Gain & Balanced Incremental MMR)**: Pairs each DB item with the highest-utility external cluster via `U = 100 * (0.45 * S_match + 0.35 * T_norm + 0.20 * Q_db) * I_gain` (`MIN_MATCH_UTILITY=32.0`, `DENSE_MATCH_THRESHOLD=0.58`), calibrating exact arXiv ↔ Hugging Face Daily Papers mirrors (`paper_mirror`) and same-origin echoes (`self_echo`) without hard bans. Normalizes sub-feeds (`arXiv / cs.AR`, `arXiv / cs.LG`, etc.) into one source family (`arxiv`), builds a source-balanced MMR candidate pool so high-volume preprint feeds never crowd out specialist outlets, and runs incremental $O(M \cdot K)$ MMR (`MATCH_MMR_LAMBDA=0.72`) combining topic/cluster deduplication with progressive source-concentration fatigue (`0.00 -> 0.06 -> 0.22 -> 0.40 -> 0.58`). LLM verification preserves full DB/trend context and returns `is_true_match`, `match_type` (`direct`/`adjacent`/`none`), and a concise internal `rationale` for rejection logging without emitting bulky tweet copy.
   - **Track 2B (X/Twitter-Native Pre-Viral Engine — Strict <=72h Refresh)**: Enforces a fail-closed 72h freshness gate (`src/time_utils.py`) across RFC 2822/ISO/scraped dates + URL date guards + `StateStore` cooldown rotation (`PREVIRAL_COOLDOWN_HOURS=24`). Ranks fresh DB items using an X Phoenix (`xai-org/x-algorithm`) calibrated quantitative model (reply/quote/mutual-reply polarity, `share_via_copy_link`/DM-share density, X cashtag/entity liquidity bridge, PR-fluff guard, source information asymmetry, multi-source/cross-bot convergence, corpus novelty vs. 14-day archive, macro external wave adjacency, and 24h half-life freshness decay) blended 40/60 with full-context, lean-output LLM scoring (`x_virality_score`, `target_cashtags`, concise `virality_drivers`) and brief item overviews from the upstream DBs.
5. **Resilient Daemon & Compact HTML-Escaped Telegram Delivery (`src/autonomous_daemon.py`, `src/telegram_notifier.py`)**:
   - Watches all 3 bot DBs via lightweight `os.stat()` pre-checks before reading SQLite watermarks, isolates exceptions per cycle, handles `SIGTERM`/`SIGINT`, and sends compact HTML-escaped Telegram digests (Part 1 + Part 2A + Part 2B brief overviews) + JSON/Markdown attachments.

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
