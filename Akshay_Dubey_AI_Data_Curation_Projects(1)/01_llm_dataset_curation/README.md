# LLM Training Dataset Curation & Quality Validation

A reproducible Python pipeline that normalizes text, filters empty/short records,
removes exact duplicates with SHA-256 fingerprints, and emits curated JSONL plus
a quality report.

## Run
```bash
python curate.py
```
Optional arguments: `--input`, `--output`, `--report`.
The included JSONL file is a small synthetic demonstration dataset. Exact duplicate
detection is implemented; MinHash/LSH near-duplicate detection is a possible extension.
