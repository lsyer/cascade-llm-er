# MINEC System (Open-Source Snapshot)

A self-contained snapshot of the system that produced the MINEC corpus,
matching the pipeline described in the paper (two-layer Rule-LLM cascade,
feedback loop, provenance-grounded L2 judgment, Nebula Graph storage).
It is a **paper-tied snapshot**, not the continuously deployed production
system, and is frozen at the paper's experiment stage.

## Run

```bash
cd system/
cat > .env <<'ENV'
POSTGRES_DB=usn_monitor
POSTGRES_USER=usn
POSTGRES_PASSWORD=usn
DATABASE_URL=postgresql://usn:usn@db:5432/usn_monitor
LLM_BASE_URL=<your OpenAI-compatible endpoint>
LLM_API_KEY=<your key>
LLM_MODEL=<model id>
ENV
docker compose up -d
```

- Postgres loads `postgres_schema.sql` + `postgres_data.sql` (entities,
  news-source configuration, equipment positions; article bodies are
  redacted for licensing—titles and URLs are kept, and the scraper can
  re-fetch originals from the source feeds).
- The API serves the compiled frontend on `127.0.0.1:8100`.
- LLM-dependent services (extraction, L2 judgment) require the three
  `LLM_*` variables; L1 scoring, fusion, and the graph UI work without them.
- `nebula_verify.py` / `nebula_schema.ngql` set up and check the graph store.
