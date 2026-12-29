# AI Data Curation & Dataset Quality Portfolio

End-to-end Python pipelines for **LLM pre-training corpus curation, post-training reasoning & preference QA, and multimodal speech auditing** built on public benchmark datasets.

## Audited Pipeline Summary

| Module | Public Dataset | Core Techniques | Audited Results |
| :--- | :--- | :--- | :--- |
| **Pre-Training Web Curation** | FineWeb-Edu | Unicode normalization, heuristic filtering, SHA-256 exact dedup, MinHash/LSH near-dedup, 13-gram contamination checks | Schema-validated Parquet shards with full retention tracking |
| **Reasoning & Preference QA** | GSM8K & UltraFeedback | Margin scoring, automated schema validation, Cohen's κ inter-annotator agreement, HITL routing | **2,000** preference pairs audited; **34.45%** low-margin flags; **1,053** rows routed for HITL review |
| **Multimodal Speech Auditing** | OpenSLR LibriSpeech | Audio duration/format checks, transcript normalization, speech-text alignment validation | **1.79 hours** of speech-text data validated |
| **Total Coverage** | Multi-Modal Shards | Reproducible Python pipelines & automated QA checks | **15,473 total records audited** |

## Core Pipelines

### 1. Pre-Training Web Corpus Curation (`FineWeb-Edu`)
- Streaming text ingestion and Unicode normalization via Hugging Face `datasets` and `PyArrow`.
- Multi-stage deduplication combining **SHA-256** exact matching with **MinHash/LSH** near-deduplication.
- **13-gram** benchmark contamination checks and Parquet serialization for downstream LLM training.

### 2. Post-Training Reasoning & Preference QA (`GSM8K` & `UltraFeedback`)
- Automated audit of reasoning traces and preference pairs to catch formatting errors, empty fields, and low-margin reward splits (**34.45%** flagged across 2,000 pairs).
- Inter-annotator agreement calculation using **Cohen's κ** and automated export of **1,053** high-risk rows for Human-in-the-Loop (HITL) review.

### 3. Multimodal Speech & Audio QA (`OpenSLR LibriSpeech`)
- Automated validation of **1.79 hours** of speech-text pairs covering audio integrity, duration thresholds, and transcript normalization for ASR/TTS readiness.

## Tech Stack
- **Languages & Storage:** Python, Apache Arrow (`PyArrow`), Parquet, JSON/JSONL, SQL
- **Data Curation & QA:** Hugging Face `datasets`, MinHash/LSH, Pandas, `pytest`, LangChain

## Contact
- **Akshay Dubey** — B.Tech CSE '27 | AI Data Curator
- **GitHub:** [akshaydub678-sys](https://github.com/akshaydub678-sys)

