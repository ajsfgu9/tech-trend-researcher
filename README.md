# Tech Trend Researcher

Multi-database technological discovery & pre-viral X qualification engine built to surface important developments across AI hardware, AI software stacks, and frontier deep-tech — and qualify the highest-signal items for downstream X/Twitter publishing — by pairing live external developer/research momentum with your three upstream bots:

1. **`jijiji88888/ai-hardware-bot`** (`agi_hardware_trends.db` / `agi_hardware_trends2.db`)
2. **`ajsfgu9/frontier-deeptech-bot`** (`frontier_deeptech_trends.db`)
3. **`ajsfgu9/ai-software-stack-quantum-bot`** (`ai_stack_trends.db`)

## Architecture (Unbiased Tech Discovery × X Phoenix Qualification)

1. **Strictly External Live Collectors (`src/external_collectors.py`)**:
   - Collects **only external** live developer and research momentum — never mixes internal bot databases into trend discovery:
     - **Hacker News (Algolia `search_by_date`)**: Combines general surging stories with 12 single-term technical domain queries (`nvidia,tsmc,semiconductor,photonics,hbm,llm,inference,cuda,quantum,robotics,fusion,biotech`, `HN_DOMAIN_MIN_POINTS=5`). Excludes only recurring monthly job/hiring meta-threads (`Ask HN: Who is hiring?`) with zero bans on `Show HN` or technical discussions.
     - **GitHub Velocity (`search/repositories`)**: Tracks recently created high-traction repos (`created:>14d`) across three frontier queries (AI kernels/inference, silicon/photonics/quantum/robotics/biotech, quantization/compilers/NPUs/CRISPR) with snapshot-to-snapshot star deltas in SQLite.
     - **Hugging Face Daily Papers (`/api/daily_papers`)**: Live AI/ML/systems paper upvotes and discussions.
     - **Lobste.rs (`/hottest.json`)**: High-signal engineering and systems discussions.
     - **Optional Authenticated Social Collectors**: Bluesky (PDS auth), Reddit (OAuth `client_credentials`), and X API v2 (`X_BEARER_TOKEN`), cleanly disabled when keys are unset.
2. **Read-Only Multi-DB Bridge (`src/db_bridge.py`, `src/time_utils.py`)**:
   - Reads all 3 bot SQLite databases across schema variants (`hardware_domain`/`stack_layer`, `ai_revolution_thesis`/`ai_stack_thesis`) and parses heterogeneous timestamps (RFC 2822 RSS `pubDate`, ISO-8601, scraped human dates, Unix epochs) into UTC.
   - Works directly with the 3 bots' existing **Docker named volumes** mounted `:ro` via safe temporary WAL snapshots when needed.
3. **Exact Artifact Linking, Order-Independent UPGMA Clustering & Dependence-Discounted Empirical-Bayes Confidence (`src/similarity.py`, `src/trend_detector.py`)**:
   - Links external signals referencing the **exact same canonical URL or arXiv paper ID** (across `arxiv.org` and `huggingface.co/papers`) at similarity `1.0` before UPGMA clustering so cross-platform corroboration is never missed due to paraphrased titles.
   - Clusters external signals using **Average-Linkage Agglomerative Clustering (UPGMA)** so merges depend strictly on pairwise similarity rather than arrival speed.
   - Normalizes engagement velocity, intensity, cluster-lead selection, and snapshot acceleration relative to each platform's own percentile and median rate, then applies **Dependence-Discounted Empirical-Bayes Noisy-OR Confidence** (`C = 1 - prod((1 - c_i) ** w_i)`, `N_eff = sum(w_i)`): collapses same-platform duplicates/syndications (`w = 0`), discounts the same underlying paper/URL appearing across multiple platforms (`w = 0.45 / k`) and cross-platform syndicated copies (`w = 0.35 / k`), and discounts same-publisher follow-ups (`w = 0.50 / k`) so correlated echoes never masquerade as independent corroboration.
   - Supports **dual-provider dense embeddings** (`EMBEDDING_PROVIDER=gemini|openrouter|none` + optional `EMBEDDING_FALLBACK_PROVIDER`) cached in SQLite (`embedding_cache`) for both external signals and DB items, reusing L2-normalized cluster centroids directly in Track 2A with transparent fallback to **sparse TF-IDF + Szymkiewicz–Simpson overlap**.
4. **Two-Track Output 2 (`src/matcher.py`, `src/previral_x.py`, `src/llm_client.py`)**:
   - **Track 2A (Live Trend × Bot DB Matches — Full-Corpus On-the-Fly MMR + Empirical-Bayes Cluster Precision)**:
     - Pairs each DB item with its highest-fit live external cluster (anchored on rescaled match fit above dense baseline so high-`trend_score` hub clusters cannot hijack unrelated DB items) and scores `U = 100 * (0.50 * s_fit_eff + 0.28 * T_norm + 0.22 * Q_db) * (0.55 + 0.45 * s_fit_eff) * I_gain` (`MIN_MATCH_UTILITY=32.0`, `DENSE_MATCH_THRESHOLD=0.58`), plus **exact canonical URL / arXiv ID artifact matching** (`combined >= 0.95`).
     - **Specific-Term Dense Drift Guard**: generic domain tokens (`agent`, `ai`, `model`, `llm`, `engine`, etc.) and high-frequency corpus terms (`>=5%` DF) cannot bypass the dense drift floor (`>= 0.68`) or inflate lexical overlap scores.
     - Factual corroboration accounting (`I_gain`): `cross_source` (`1.00`), `same_platform_related` (`0.68..0.85`), exact `arXiv ↔ hf_daily_papers` `paper_mirror` (`0.45..0.75`), and single-platform `self_echo` (`0.22..0.58`).
     - Runs **full-corpus exact on-the-fly MMR** (`cand_vecs @ cand_vecs[ci]` / sparse postings) across **100% of surviving candidates** — **zero 150-item truncation, zero per-source pool quotas, zero artificial publisher penalties, and zero hard per-cluster rejection bans**. Deduplicates strictly on semantic topic & cluster overlap (`0.60 * item_sim + 0.40 * same_cluster`) while smoothly discounting rejected clusters via **Empirical-Bayes cluster precision** (`w_prec(c) = (3 + A_c) / (3 + A_c + R_c)`), so noisy hub clusters yield LLM budget immediately without ever permanently deleting valid deeper matches.
     - LLM verification preserves full DB/trend context and returns lean JSON (`is_true_match`, `match_type`, concise internal `rationale` for rejection logging).
   - **Track 2B (Pre-Viral X Picks — Strict <=72h Tech Breakthrough × Dec 2026 Phoenix Engine)**:
     - Enforces a fail-closed 72h freshness gate (`src/time_utils.py`) + URL/arXiv date guards + `StateStore` cooldown rotation (`PREVIRAL_COOLDOWN_HOURS=24`).
     - Ranks fresh DB items on **technological substance × Dec 2026 X Phoenix (`xai-org/x-algorithm` `param.rs`) distribution (0–100)**: technical mechanism & reply/quote polarity (`18`), empirical proof & copy-link/DM-share density (`16`), upstream domain-bot conviction (`16`), cross-source/cross-bot convergence (`10`), corpus novelty (`9`), primary/specialist source asymmetry (`9`), **substance-gated & context-aware** X liquidity/ecosystem bridge (`10`, capped at `2` when lacking hard metrics/mechanisms and guarded against robotics `arm`, electrical `18A`, `meta-learning`, and satellite `constellation` false positives), X-aligned 24h freshness decay (`12`), wave adjacency (`+4/-4`), and strict PR-fluff suppression (`-22` for `not_interested`/`mute` protection).
     - Deduplicates near-identical fresh items, builds a **pure-merit top-15 shortlist** (no artificial per-bot quotas), and blends 40/60 with a lean 5-pillar Tech Breakthrough × X Phoenix LLM rubric (returns scores, cashtags, and concise drivers without drafting tweets inside this repo).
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
