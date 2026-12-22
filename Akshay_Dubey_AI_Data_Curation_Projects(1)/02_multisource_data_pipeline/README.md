# Multi-Source Data Acquisition & Processing Pipeline

A local, reproducible ingestion demonstration that processes records from a
source-tagged JSON export, validates required fields, removes duplicate
source/record identifiers, and writes JSON, CSV, and a pipeline report.

## Run
```bash
python pipeline.py
```
The bundled data is synthetic. For live ingestion, connect an approved public API
or permitted source and map its response to the documented record schema. This
starter demonstrates downstream ingestion and validation, not a live scraper.
