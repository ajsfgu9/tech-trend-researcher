# Tech Trend Researcher

Multi-database technological discovery & pre-viral X qualification engine built to surface important developments across AI hardware, AI software stacks, and frontier deep-tech — and qualify the highest-signal items for downstream X/Twitter publishing — by pairing live external developer/research momentum with your three upstream bots:

1. **`jijiji88888/ai-hardware-bot`** (`agi_hardware_trends.db` / `agi_hardware_trends2.db`)
2. **`ajsfgu9/frontier-deeptech-bot`** (`frontier_deeptech_trends.db`)
3. **`ajsfgu9/ai-software-stack-quantum-bot`** (`ai_stack_trends.db`)

## Architecture (Unbiased Tech Discovery × X Phoenix Qualification)

1. **Strictly External 3-Layer Causal Propagation Collectors (`src/external_collectors.py`)**:
   - Collects **only external** live signals across a **$0 core stack** requiring zero paid X or Reddit API keys — never mixes internal bot databases into trend discovery:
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
     - **Layer L3 — Media & Consensus**:
       - **Techmeme Frontpage Clusters** (`techmeme.com/feed.xml`): zero-auth real-time proxy for tech-media and Tech Twitter consensus velocity using clustered reaction link counts (with XXE/size guards and lead external URL extraction).
       - **Legacy / Paid Social APIs**: Reddit OAuth is retired/disabled by default (`ENABLE_REDDIT_COLLECTOR=false`); X API v2 stays cleanly skipped when `X_BEARER_TOKEN` is blank.
2. **Read-Only Multi-DB Bridge (`src/db_bridge.py`, `src/time_utils.py`)**:
   - Reads all 3 bot SQLite databases across schema variants (`hardware_domain`/`stack_layer`, `ai_revolution_thesis`/`ai_stack_thesis`) and parses heterogeneous timestamps (RFC 2822 RSS `pubDate`, ISO-8601, scraped human dates, Unix epochs) into UTC.
   - Works directly with the 3 bots' existing **Docker named volumes** mounted `:ro` via safe temporary WAL snapshots when needed.
3. **Exact Artifact Linking, Order-Independent UPGMA Clustering & Dependence-Discounted Empirical-Bayes Confidence (`src/similarity.py`, `src/trend_detector.py`)**:
   - Links external signals referencing the **exact same canonical URL or arXiv paper ID** (across `arxiv.org` and `huggingface.co/papers`, plus case-insensitive `github.com`/`huggingface.co` paths) at similarity `1.0` before UPGMA clustering so cross-platform corroboration is never missed due to paraphrased titles.
   - Clusters external signals using **Average-Linkage Agglomerative Clustering (UPGMA)** so merges depend strictly on pairwise similarity rather than arrival speed.
   - Normalizes engagement velocity, intensity, cluster-lead selection, and snapshot acceleration relative to each platform's own percentile and median rate, then applies **Dependence-Discounted Empirical-Bayes Noisy-OR Confidence** (`C = 1 - prod((1 - c_i) ** w_i)`, `N_eff = sum(w_i)`, `P_eff`, `L_eff`) and **3-layer causal propagation scoring** (`L1 -> L2 -> L3`, tagging clusters as `artifact_spark`, `builder_debate`, `media_consensus`, `builder_wave`, `narrative_wave`, or `full_propagation`): collapses same-platform duplicates/syndications (`w = 0`), discounts the same underlying paper/URL appearing across multiple platforms (`w = 0.45 / k`) and cross-platform syndicated copies (`w = 0.35 / k`), and discounts same-publisher follow-ups (`w = 0.50 / k`) so correlated echoes never masquerade as independent corroboration.
   - Uses **OpenRouter dense embeddings** (`EMBEDDING_PROVIDER=openrouter|none`, default `qwen/qwen3-embedding-8b` at `EMBEDDING_DIMENSIONS=1536`) cached in SQLite (`embedding_cache`) for single-model vector-space consistency across external signals and DB items, reusing L2-normalized cluster centroids directly in Track 2A with transparent fallback to **sparse TF-IDF + Szymkiewicz–Simpson overlap**.
4. **Two-Track Output 2 (`src/matcher.py`, `src/previral_x.py`, `src/llm_client.py`)**:
   - **Track 2A (Live Trend × Bot DB Matches — Full-Corpus On-the-Fly MMR + Empirical-Bayes Cluster Precision)**:
     - Pairs each DB item with its highest-fit live external cluster (anchored on rescaled match fit above dense baseline so high-`trend_score` hub clusters cannot hijack unrelated DB items) and scores `U = 100 * (0.52 * s_fit_eff + 0.26 * T_norm + 0.22 * Q_db) * I_gain` (`MIN_MATCH_UTILITY=32.0`, `DENSE_MATCH_THRESHOLD=0.58`), plus **exact canonical URL / arXiv ID artifact matching** (`combined >= 0.95`).
     - **Specific-Term Dense Drift Guard**: generic domain tokens (`agent`, `ai`, `model`, `llm`, `engine`, etc.) and high-frequency corpus terms (`>=5%` DF) cannot bypass the dense drift floor (`>= 0.68`) or inflate lexical overlap scores.
     - Factual corroboration accounting (`I_gain`): `cross_source` (`1.00`), `same_platform_related` (`0.68..0.85`), exact `arXiv ↔ hf_daily_papers` `paper_mirror` (`0.45..0.75`), and single-platform `self_echo` (`0.22..0.58`, covering HN, GitHub/Releases, HF Models, Mastodon, and Techmeme).
     - Runs **full-corpus exact on-the-fly MMR** (`cand_vecs @ cand_vecs[ci]` / sparse postings) across **100% of surviving candidates** — **zero 150-item truncation, zero per-source pool quotas, zero artificial publisher penalties, and zero hard per-cluster rejection bans**. Deduplicates strictly on semantic topic & cluster overlap (`0.60 * item_sim + 0.40 * same_cluster`) while smoothly discounting rejected clusters via **Empirical-Bayes cluster precision** (`w_prec(c) = (3 + A_c) / (3 + A_c + R_c)`), so noisy hub clusters yield LLM budget immediately without ever permanently deleting valid deeper matches.
     - LLM verification preserves full DB/trend context and returns lean JSON (`is_true_match`, `match_type`, concise internal `rationale` for rejection logging).
   - **Track 2B (Pre-Viral X Picks — Silence-by-Default <=72h Dense-Semantic Outlier Breakthrough × Dec 2026 Phoenix Engine)**:
     - Enforces a fail-closed 72h freshness gate (`src/time_utils.py`) + multi-publisher URL date guards (arXiv, Nature DOI, DIGITIMES, Techmeme) + automated GitHub CI/nightly/RC tag & live-X URL exclusion + window-lifetime **no-backfill** `StateStore` cooldown (`PREVIRAL_COOLDOWN_HOURS=72`), topic-level cooldown suppression, and `previral_evaluations` rejection memory so recurring daemon cycles never drain mediocre leftovers.
     - Ranks fresh DB items (`PREVIRAL_MIN_RELEVANCE=7.0`) using **dense contrastive semantic embeddings + Dec 2026 X Phoenix (`xai-org/x-algorithm` `param.rs`) scoring (0–100)**: positive-margin-gated dense contrastive breakthrough & X debate depth (`20`, projecting items onto cached breakthrough vs. PR/survey prototype banks with sparse fallback), step-change numeric & contrastive dense empirical/open-artifact proof (`16`, suppressing PR/survey anisotropy leaks without downgrading verified lexical rigor), convex upstream domain-bot conviction (`14`, `((rel - 6.5)/3.5)^1.35`), dense cross-source/cross-bot convergence (`11`), dense corpus novelty (`10`), primary/specialist source asymmetry (`9`), **substance-gated & context-aware** X liquidity/ecosystem bridge (`9`, unlocked by dense semantic substance or hard proof, capped at `2` for PR fluff or routine surveys, and guarded against robotics `arm`, electrical `18A`, `meta-learning`, and satellite `constellation` false positives), X-aligned 24h freshness decay (`11`), wave adjacency (`+4/-4`), external-saturation disqualification (drops stories already trending in Output 1), hybrid semantic+lexical PR-fluff suppression (`-22`), and hybrid semantic+lexical routine academic/survey dampening (`-12` unless converged or refuted by dense breakthrough margin).
     - Applies a **fixed-reference 72h median+MAD statistical outlier gate** (`PREVIRAL_COHORT_Z_MIN=1.0`, `PREVIRAL_MIN_QUANT_SCORE=48.0`, cap `68.0`) and a **pure-merit silence-by-default editorial LLM rubric** (`PREVIRAL_MIN_LLM_SCORE=72.0`, `PREVIRAL_MIN_BLENDED_SCORE=65.0`, zero daily-pacing bar inflation) where `{"picks": []}` is respected without ever falling back to deterministic padding.
5. **Resilient Daemon & Compact HTML-Escaped Telegram Delivery (`src/autonomous_daemon.py`, `src/telegram_notifier.py`)**:
   - Watches all 3 bot DBs via lightweight `os.stat()` pre-checks before reading SQLite watermarks, isolates exceptions per cycle, handles `SIGTERM`/`SIGINT`, and sends compact HTML-escaped Telegram digests (Part 1 with causal layer badges + Part 2A + Part 2B brief overviews) + JSON/Markdown attachments.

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
