# Tech Trend Researcher

Multi-database technological discovery & pre-viral X qualification engine built to surface important developments across AI hardware, AI software stacks, and frontier deep-tech — and qualify the highest-signal items for downstream X/Twitter publishing — by pairing live external developer/research/market momentum with your three upstream bots:

1. **`jijiji88888/ai-hardware-bot`** (`agi_hardware_trends.db` / `agi_hardware_trends2.db`)
2. **`ajsfgu9/frontier-deeptech-bot`** (`frontier_deeptech_trends.db`)
3. **`ajsfgu9/ai-software-stack-quantum-bot`** (`ai_stack_trends.db`)

## Architecture (Unbiased Tech Discovery × X Phoenix Qualification)

1. **Strictly External 3-Layer Causal Propagation Collectors (`src/external_collectors.py`, `src/market_catalysts.py`)**:
   - Collects **only external** live signals across a **$0 core stack** requiring zero paid X or Reddit API keys (and zero extra pip dependencies) — never mixes internal bot databases into trend discovery:
     - **Layer L1 — Artifact Ignition**:
       - **Hugging Face Trending Models & Spaces** (`/api/models`, `/api/spaces` sorted by `trendingScore`): captures open-weight model drops and interactive benchmark Spaces hours before Hacker News pickup (filtering low-traction repackaged GGUF/quant mirrors).
       - **GitHub Core Infrastructure Releases** (`/repos/{owner}/{repo}/releases`): tracks milestone releases across flagship AI/serving/kernel/quantum repos (`vLLM`, `SGLang`, `llama.cpp`, `PyTorch`, `Triton`, `TensorRT-LLM`, `transformers`, `ollama`, `qiskit`, `tinygrad`, `jax`, `ROCm`), excluding drafts, prereleases, and automated CI/nightly/RC tags.
       - **GitHub Velocity** (`search/repositories`): newly created high-traction repos (`created:>14d`) across AI systems, silicon, photonics, quantum, robotics, and biotech.
       - **Hugging Face Daily Papers** (`/api/daily_papers`): live AI/ML/systems paper upvotes and discussions.
     - **Layer L2 — Builder & Curated Social**:
       - **Hacker News (Algolia `search_by_date`)**: combines general surging stories with 12 single-term technical domain queries (`nvidia,tsmc,semiconductor,photonics,hbm,llm,inference,cuda,quantum,robotics,fusion,biotech`, `HN_DOMAIN_MIN_POINTS=5`). Excludes only recurring monthly job/hiring meta-threads (`Ask HN: Who is hiring?`).
       - **Lobste.rs** (`/hottest.json`): high-signal engineering and systems discussions.
       - **Bluesky Public AppView Feeds** (`public.api.bsky.app`): zero-auth curated AI/tech/science feeds (auto-discovered or explicit AT-URIs) extracting embedded external article/paper URLs for exact cross-platform artifact linking, plus optional authenticated PDS keyword search when credentials are set.
       - **Mastodon Tech Instances** (`/api/v1/trends/links`): zero-auth trending links aggregated across `hachyderm.io`, `sigmoid.social`, and `fosstodon.org` (with strict SSRF hostname validation).
     - **Layer L3 — Media, Market & Real-Money Shocks**:
       - **Techmeme Frontpage Clusters** (`techmeme.com/feed.xml`): zero-auth real-time proxy for tech-media and Tech Twitter consensus velocity using clustered reaction link counts (with XXE/size guards and lead external URL extraction).
       - **Global Market-Wide Valuation Shocks** (`scanner.tradingview.com/{region}/scan`): queries TradingView's public multi-region equity scanner directly across US (`america`) and international semiconductor/AI hubs (`MARKET_TRADINGVIEW_REGIONS=america,taiwan,japan,korea,netherlands,germany,hongkong`; `uk`, `france`, and `switzerland` also available), enforcing USD-normalized `$1B` market-cap & `$5M` daily volume floors, server-side exchange/listing filters (including US ADRs and HKD listings), session-aligned shrunk-beta excess returns against `SMH`/`QQQ` or regional ETFs (`0050`, `1321`, `069500`, `TDT`, `EXS1`, `3033`), dual-listing ADR & dual-class US shared alert IDs, balanced US + international slots & Step 6 headline reservation, and live headline enrichment via Yahoo `/quote/{sym}/` with optional `FINNHUB_API_KEY` fallback for headlines and US last-trade freshness.
       - **Polymarket Tech/AI Odds Shocks** (`gamma-api.polymarket.com/events`): zero-auth 24h odds repricing shock detector (`>=8pp` shift on `>=$15k` 24h volume) querying tag-filtered `/events` lanes (`POLYMARKET_TAG_SLUGS=tech,ai,science`) plus a global `/events` sweep to avoid sports sub-market pagination bloat, skipping sports/crypto-price events and near-settled deadline theta decay (`prob_now <= 0.02` or `>= 0.98` on `< 35pp` moves), labeling non-binary head-to-head contracts with `outcomes[0]`, and leading `ExternalSignal.summary` with market descriptions.
       - **Legacy / Paid Social APIs**: Reddit OAuth is retired/disabled by default (`ENABLE_REDDIT_COLLECTOR=false`); X API v2 stays cleanly skipped when `X_BEARER_TOKEN` is blank.
2. **Read-Only Multi-DB Bridge (`src/db_bridge.py`, `src/time_utils.py`)**:
   - Reads all 3 bot SQLite databases across schema variants (`hardware_domain`/`stack_layer`, `ai_revolution_thesis`/`ai_stack_thesis`) and parses heterogeneous timestamps (RFC 2822 RSS `pubDate`, ISO-8601, scraped human dates, Unix epochs) into UTC.
   - Reads the databases **in place** from the 3 bots' existing Docker named volumes mounted `:ro`, whether a bot is running, was killed or was stopped. Only a WAL that cannot be used in place is copied to a private snapshot first, which is checked for a checkpoint during the copy.
   - Reports per bot what is wrong with its feed in the dashboard and the Telegram digest: `stale:<age>` when a bot has been silent for `BOT_STALE_MINUTES` or writes to another file than the configured one, `llm_down:<age>` when its LLM does not answer (the bots report this, their backlog and failing sources in `bot_state`), and when `MAX_DB_ROWS_PER_BOT` cuts the lookback window short.
   - Rescans when a bot stores new rows, at most every `DB_CHANGE_MIN_GAP_MINUTES`. Rows count as seen once a scan got through them, so a failed scan is repeated.
   - Does not take a scraped page without a date for a fresh one: the bots leave `published_at` blank when they cannot tell its age.
3. **Exact Artifact Linking, Order-Independent UPGMA Clustering & Dependence-Discounted Empirical-Bayes Confidence (`src/similarity.py`, `src/trend_detector.py`)**:
   - Links external signals referencing the **exact same canonical URL or arXiv paper ID** (across `arxiv.org` and `huggingface.co/papers`, plus case-insensitive `github.com`/`huggingface.co` paths) at similarity `1.0` before UPGMA clustering so cross-platform corroboration is never missed due to paraphrased titles.
   - Clusters external signals using **Average-Linkage Agglomerative Clustering (UPGMA)** so merges depend strictly on pairwise similarity rather than arrival speed.
   - Normalizes engagement velocity, intensity, cluster-lead selection, and snapshot acceleration relative to each platform's own percentile and median rate (scores that state a current level, such as a trending score or a 24h move, are compared with their earlier level, so a steady one is not read as fading), then applies **Dependence-Discounted Empirical-Bayes Noisy-OR Confidence** (`C = 1 - prod((1 - c_i) ** w_i)`, `N_eff = sum(w_i)`, `P_eff`, `L_eff`) and **3-layer causal propagation scoring** (`L1 -> L2 -> L3`, tagging clusters as `artifact_spark`, `builder_debate`, `media_consensus`, `builder_wave`, `narrative_wave`, or `full_propagation`).
   - Uses **OpenRouter dense embeddings** (`EMBEDDING_PROVIDER=openrouter|none`, default `qwen/qwen3-embedding-8b` at `EMBEDDING_DIMENSIONS=1536`) cached in SQLite (`embedding_cache`) for single-model vector-space consistency across external signals and DB items, reusing L2-normalized cluster centroids directly in Track 2A with transparent fallback to **sparse TF-IDF + Szymkiewicz–Simpson overlap**.
4. **Multi-Track Output 2 (`src/matcher.py`, `src/market_catalysts.py`, `src/previral_x.py`, `src/specialist_convergence.py`, `src/llm_client.py`)**:
   - **Track 2A (Live Trend × Bot DB Matches — Full-Corpus On-the-Fly MMR + Empirical-Bayes Cluster Precision)**:
     - Pairs each DB item with its highest-fit live external cluster (`MIN_MATCH_UTILITY=32.0`, `DENSE_MATCH_THRESHOLD=0.58` until the embedding model's own background is calibrated), plus **exact canonical URL / arXiv ID artifact matching** (`combined >= 0.95`), specific-term dense drift guard (`>= 0.68`), factual corroboration accounting (`I_gain`), and cap-free Empirical-Bayes cluster precision discounting (`w_prec(c) = (3 + A_c) / (3 + A_c + R_c)`).
   - **Track 2A-Catalyst (Entity-Catalyst Reverse Retrieval — `src/market_catalysts.py`)**:
     - When an L3 equity valuation shock or Polymarket odds shock fires *before* HN/GitHub notices, reverse-queries fresh (`<=72h` equity / `<=96h` Polymarket, `rel >= 7.5`) bot DB records using safe context-aware entity boundaries (blocking short/ambiguous tokens like `ai`, `on`, `block`, robotics `arm`, and `meta-learning`) + cache-stable semantic alignment, `StateStore` cooldowns & LLM rejection caching (`CATALYST_COOLDOWN_HOURS=36`), and a dedicated catalyst-causality LLM verifier passing live headlines / Polymarket resolution details.
   - **Track 2B (Pre-Viral X Picks — Silence-by-Default <=72h Dense-Semantic Outlier Breakthrough × Dec 2026 Phoenix Engine)**:
     - Enforces a fail-closed 72h freshness gate + multi-publisher URL date guards + automated GitHub CI/nightly/RC tag & live-X exclusion + window-lifetime no-backfill cooldown + `previral_evaluations` rejection memory.
     - Ranks fresh DB items (`PREVIRAL_MIN_RELEVANCE=7.0`) using positive-margin-gated dense contrastive semantic embeddings + Dec 2026 X Phoenix weights, fixed-reference 72h median+MAD outlier gating, and pure-merit silence-by-default LLM qualification.
   - **Track 2C (Isolated Cross-Bot Specialist Convergence Radar — `src/specialist_convergence.py`)**:
     - Strictly isolated from Output 1 (zero circular leakage). Runs UPGMA clustering over fresh (`<=48h`, `rel >= 7.5`) DB records across all 3 bots, collapsing cross-bot exact artifact/title duplicates and same-venue follow-ups, and surfaces topics where `>=2` genuinely independent specialist publishers converge — tagged `EARLY` (pre-external) or `CONFIRMED` against Output 1.
5. **Resilient Daemon & Compact HTML-Escaped Telegram Delivery (`src/autonomous_daemon.py`, `src/telegram_notifier.py`)**:
   - Watches all 3 bot DBs via lightweight `os.stat()` pre-checks before reading SQLite watermarks, isolates exceptions per cycle, handles `SIGTERM`/`SIGINT`, and sends compact HTML-escaped Telegram digests (Part 1 with causal layer badges + Part 2A & Catalyst Context + Part 2B + Part 2C Specialist Convergence) + JSON/Markdown attachments. The full ranked digest goes out every `FULL_DIGEST_INTERVAL_HOURS` (default 3h). In between, an update lists only what the reader has not been shown yet; what does not fit follows in the next update.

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
