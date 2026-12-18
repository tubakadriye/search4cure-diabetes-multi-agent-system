# Enterprise deployment, evaluation, and scale-out

## Research workflow and citation contract

Search4Cure still indexes PDF content at the page level: each page's extracted text and rendered image are retained, with SBERT/CLIP vectors in PostgreSQL/pgvector. Article, image, and tabular data remain separate retrieval domains behind their own MCP/A2A specialists. A coordinator can combine those evidence sources; it is not intended to be only a free-form question-answering bot.

The coordinator now requests evidence-grounded answers, exact retrieved title/page/source URL citations, explicit evidence gaps, and a compact comparison table for multi-study questions. Retrieval results include a deterministic citation string from stored metadata. The system intentionally does not invent missing author/year/DOI/journal fields. For stronger bibliographies, ingest and validate structured Crossref/PubMed metadata and persist DOI, authors, journal, year, and license as first-class fields before generating APA/Vancouver references.

The Literature synthesis workflow is separate from the single-turn chat: it enumerates the authenticated user's indexed PDF documents, extracts a structured row for each paper in sequence, validates model-proposed quotations against page text, then creates a cross-study summary. Project state and rows persist in PostgreSQL (`research_projects`, `research_studies`) and have owner-scoped RLS. CSV export supports spreadsheet workflows. A project can cover up to 500 indexed papers; processing time scales with paper count and local inference speed. The final narrative is not a registered systematic review or evidence-grade assessment; have researchers verify every field and evaluate bias.

```mermaid
flowchart LR
	U[Researcher] -->|HTTPS + OIDC/MFA| ING[Private ingress]
	ING --> WEB[Stateless FastAPI / Coordinator replicas]
	WEB --> PG[(Managed PostgreSQL + pgvector<br/>documents, page text/images metadata, embeddings, reviews, ADK sessions)]
	WEB --> REDIS[(HA Redis / durable ingestion broker)]
	REDIS --> WORK[Isolated ingestion workers]
	WORK --> PG
	WORK --> OBJ[(Encrypted shared object storage<br/>page renders and quarantine)]
	WEB --> A2A[Private A2A agents]
	A2A --> MCP[Article / Image / Tabular MCP]
	MCP --> PG
	A2A --> GPU[Private GPU model-serving pool]
	WEB --> OBS[Private OTLP collector + Prometheus]
	A2A --> OBS
	WORK --> OBS
```

This is the recommended target topology, not a claim that the current Compose deployment already implements those managed services or horizontal replicas.

## Persistent sessions and retention

ADK conversation sessions use `DatabaseSessionService` with an async PostgreSQL connection. In Docker, `ADK_SESSION_DATABASE_URL` uses the app database identity and the `asyncpg` driver. The service creates/manages its session tables; retain a database backup before changing Google ADK versions, and follow ADK's session-schema migration notes when upgrading across a schema-changing release.

Agent history is bound to the authenticated user and auth-session ID. It is removed on logout/session rotation and expired histories are pruned by the scheduled cleanup. Keep `SESSION_TTL_HOURS` short enough for your policy and set explicit review/content retention values in production. Conversation text is sensitive research data: restrict database access, encrypt backups, and validate retention/deletion behavior in your own environment.

## Monitoring

- Prometheus metrics: `GET /internal/metrics`, protected by `Authorization: Bearer $METRICS_TOKEN`. The endpoint returns 404 unless a non-empty token is configured. Keep it on a private monitoring path and rotate the token.
- Metrics include request counts/duration by route template and status, coordinator-turn duration/outcome, Article/Image/Tabular A2A specialist duration/outcome, and LiteLLM model request duration/success/error by configured model name. They do not label metrics with queries, user IDs, filenames, or document content.
- OpenTelemetry traces are created for FastAPI and outbound HTTPX calls. Set `OTEL_EXPORTER_OTLP_ENDPOINT` (for example, an internal collector's OTLP/HTTP endpoint) or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` to export them. Without an endpoint, traces are not exported.
- Treat traces as potentially sensitive operational data; do not enable body/header capture in the collector, apply access controls and retention, and verify your collector's redaction policy.

## Retrieval-quality evaluation

Create a UTF-8 JSONL gold set with one object per query, e.g. `{"query":"study outcome in cohort X","relevant_page_ids":["<page UUID>"]}`. Keep the gold set de-identified and version it with the embedding/model configuration. Run `python -m app.services.evaluate_retrieval --dataset /path/to/gold.jsonl --user-id <authorized-user-uuid>` in an environment configured with the read-only database role. The report gives macro Recall@1/3/5, HitRate@1/3/5, and MRR. Add separate gold sets for image and table retrieval before interpreting these article-only scores as overall system quality. Compare metrics before changing chunking, OCR, embedding models, top-k, or reranking.

## Full integration and load tests

The live integration test is `tests/integration/test_full_research_flow.py`. It exercises login + CSRF, PDF/image/CSV upload, Redis queue, malware scan and worker, embeddings + PostgreSQL persistence, all three Coordinator→A2A→MCP retrieval branches, persisted answer drafts, and human approval. It requires the complete Compose stack, downloaded local models, a test login, and actual running services; it is deliberately not part of the fast unit-test run.

A small k6 chat smoke-load script is at `tests/load/chat.js`. Keep it below configured per-user rate limits; it uses one shared test session and is not a multi-tenant load model. Do not use production research data for testing.

## Private-cloud / high-availability target

The current Compose topology is a **single-host private deployment**, not a demonstrated HA or cloud deployment. For an enterprise target, use this separation of responsibilities:

1. Run multiple stateless web/Coordinator replicas behind private HTTPS ingress. Share secrets through a managed secret store, not container environment files; keep A2A/MCP/private database networks inaccessible from user workloads.
2. Use a managed PostgreSQL deployment with pgvector, automated backups/PITR, zone redundancy where supported, connection pooling, and tested failover. ADK session persistence depends on this database being available.
3. Replace the single-host page-image volume with encrypted object storage or a supported shared storage layer; preserve tenant checks and short-lived authenticated image access.
4. Use managed Redis with persistence/HA for rate limiting and queue state, or move ingestion to a durable broker with visibility timeout, dead-lettering, retries, and idempotent job handling before scaling workers horizontally.
5. Keep ingestion workers isolated from the web tier and autoscale on queue depth only after the queue supports safe acknowledgements/idempotency. Validate pgvector query plans and pool limits under representative data volumes.
6. Serve local models on private GPU-backed inference nodes. Size replicas using measured tokens/sec, model memory, concurrency, and queueing latency; configure readiness only after weights are loaded. The current Ollama endpoint and LiteLLM model configuration are local-stack oriented and require an explicit provider/service adaptation before using a different model-serving platform.
7. Run the integration flow against the deployed private environment, then perform failure-injection (database failover, Redis loss, model saturation, worker restart), backup restore drills, and an authorized load test. Record p50/p95/p99 latency, error/429 rates, queue age, GPU memory/utilization, retrieval quality, and cost.

Do not claim cloud readiness, HA, compliance, or capacity from a passing local Compose test. Those require target-specific network/identity/IaC decisions and tests on the actual infrastructure.