# Search4Cure.AI — private FastAPI + PostgreSQL/pgvector deployment

Search4Cure is a private multimodal research assistant for indexed PDF pages, visual figures and uploaded CSV/XLSX/JSON datasets. It uses FastAPI, PostgreSQL/pgvector, local embedding models and Ollama. A2A connects the Coordinator to three specialist agents; each specialist receives access only to its corresponding read-only MCP retrieval service.

## Security scope

This release is configured as a **private, allowlisted installation** with no public registration. It supports user ownership, dataset-level authorization and PostgreSQL Row-Level Security for approved users, but it is not a hosted multi-tenant SaaS. Production requires a managed OIDC provider with MFA, the HTTPS Caddy profile, explicit retention settings and independent cross-user authorization testing. Do not use it for identifiable patient data or clinical decisions without a separate privacy, threat-model and security review.

### Controls implemented

- Argon2id password hashing; a single administrator is provisioned from `.env`; there is no default account or public sign-up.
- Opaque server-side sessions; only SHA-256 session-token hashes are stored in PostgreSQL. Login rotates sessions, sessions expire, logout revokes the session, and password rotation removes existing sessions.
- `HttpOnly`, `SameSite=Strict` cookies; `Secure` cookies and HSTS in production; a `__Host-` cookie name when Secure is enabled.
- CSRF token plus same-origin `Origin` and Fetch Metadata validation on state-changing browser requests.
- Redis-backed login and API rate limits that fail closed if Redis is unavailable; login throttling is counted independently per normalized email and per source IP.
- Trusted Host checks, restrictive CSP and other security headers; FastAPI docs/OpenAPI are disabled.
- Streaming request-body byte limits, request/file-count caps, extension/signature matching, PDF page/render limits, image pixel/decompression checks, and XLSX ZIP entry/expansion/path checks.
- No arbitrary user URL downloader. Open-access import is restricted to HTTPS arXiv/NCBI sources with bounded responses and manually validated redirects.
- Uploaded query images are temporary and removed after search; old temporary query images are cleaned after 24 hours. Quarantine payloads are cleaned after 7 days.
- Tabular uploads require a de-identification attestation and are rejected when common direct-identifier column names (such as patient ID, name, email, date of birth or medical-record number) are detected. This heuristic is not a de-identification guarantee.
- Stored page images are not exposed through public static routes. Authenticated page-image routes verify the resolved path remains under the page store.
- PostgreSQL has separate app-write, web-read, content-read, tabular-read and ingestion roles. Article/Image MCP receive `SELECT` only on document/page tables; Tabular MCP receives `SELECT` only on dataset/row tables; the ingestion worker can insert content and update its own queue jobs but cannot read users or delete content.
- Each A2A specialist has a different bearer secret. The web Coordinator is the only service that receives all three secrets; each specialist receives only its own. The A2A HTTP gate also rejects oversized bodies, including chunked requests.
- A2A/MCP ports, PostgreSQL, Redis and Ollama are not published to the host. MCP relies on private Docker-network isolation and must never be published or joined by untrusted containers.
- App/MCP/agent containers run as an unprivileged UID with read-only root filesystems, temporary filesystems, dropped Linux capabilities and `no-new-privileges`. MCP page storage is mounted read-only; embedding caches are separated by service.
- Runtime exception messages are not returned to browsers or copied verbatim into logs.

These controls reduce common risks; they are not a penetration test, formal security audit, compliance certification or guarantee of security. The FastAPI web process has write access to this instance's database by design. A compromise of that process can affect all data in this single-admin installation. Untrusted PDF, Office and image parsing runs in a separate ingestion-worker container after quarantine and malware scanning. The worker uses a dedicated PostgreSQL role with narrowly scoped insert privileges and cannot read user accounts or delete research records. For high-assurance deployments, add OS-level sandboxing, a stronger parser isolation boundary and internal service mTLS.

## 1. Requirements

- Docker Engine and Docker Compose plugin.
- 16 GB RAM recommended for local inference. On an 8 GB Mac use the small `qwen3:1.7b` model; larger models can be killed by the OS/container memory limit.
- Enough disk for PostgreSQL, Ollama models, embedding caches and rendered page images.
- On Apple Silicon Macs, Compose runs the current amd64-only ClamAV image through Docker Desktop emulation; malware scanning and initial signature download may be slower.

## 2. Prepare local configuration and secrets

```bash
cp .env.example .env
chmod 600 .env
python3 scripts/setup_local_env.py
```

The setup script generates a separate random value for each missing or placeholder secret, writes them directly into `.env`, and updates the database and Redis connection strings to use the matching passwords. Existing non-placeholder secrets are kept. It then asks for the administrator email and prompts for a local admin password twice; password input is hidden. Secret values are not printed by the script.

If the script reports that `python3` is unavailable, install Python 3 and rerun it. Do not paste `.env` contents or generated credentials into chat or commit the file. The script sets `.env` permissions to owner-only.

If `.env` already exists, do not copy the example over it; run only `python3 scripts/setup_local_env.py`. The script fills missing/placeholders, preserves valid existing secrets, and refreshes the matching connection strings.

Never commit `.env`, send it in chat, or store it in a repository. `.env` is ignored by Git. Use a secret manager rather than a plaintext `.env` for production deployments.

The local-development example has `COOKIE_SECURE=false` because the browser uses HTTP on loopback. This is only for local use. Production must use HTTPS, `COOKIE_SECURE=true`, `APP_ENV=production`, a canonical `PUBLIC_ORIGIN=https://...` and an explicit `ALLOWED_HOSTS` entry for that hostname.

## 3. Start locally

```bash
docker compose config
docker compose up -d --build
```

The first `docker compose up -d --build` now runs one-time initializers: Ollama pulls the configured chat and vision models; a separate egress-enabled initializer downloads the MiniLM/CLIP embedding weights to a persistent Docker cache. The ingestion and retrieval services consume that cache offline and do not need outbound Hugging Face access. Initial downloads take time and need internet access. On an 8 GB Mac the default `qwen3:1.7b` is selected; inference uses one parallel model and a 4096-token context to reduce memory pressure. For a manually changed `OLLAMA_MODEL`, Compose pulls that setting on the next `up`.

Open <http://localhost:8000> and sign in with the configured administrator credentials. `ENABLE_VISION_SUMMARY=false` keeps optional vision summarisation disabled; CLIP-based visual retrieval still works. The app does not require a paid model API key.

### Literature synthesis (not just chat)

In the **Literature synthesis** panel, enter a focused research question and choose **Analyze indexed articles**. The system processes every currently indexed PDF owned by the signed-in user (up to 500 papers per project), sequentially. For each paper it extracts population, design, sample size, intervention/exposure, comparator, outcomes, findings, limitations, relevance, and short verbatim page quotations. It then generates a cross-study narrative from the completed extractions. Progress and each completed study row are persisted as `research_projects` and `research_studies` in PostgreSQL, protected by owner-based RLS. You can reopen saved projects after signing in again and download the matrix as CSV for Excel or further analysis.

Analysis is local and can take a long time, especially on an 8 GB Mac. It examines the **PDFs already fully indexed in your account**; importing papers alone does not count until their ingestion jobs complete. For fidelity, quotations are checked against extracted page text and use stored title/page/source URL metadata. This is a literature-review aid, not a systematic-review certification: verify each row against the original paper, assess study quality and bias yourself, and do not treat model extractions or citations as authoritative without checking them. The CSV and saved project data are stored in PostgreSQL; ordinary chat answers are still saved separately as editable reviews. Interrupted projects can be reopened and resumed; completed rows are kept rather than reprocessed.

**Important for an existing PostgreSQL volume:** `postgres-init/01-init.sql` is executed only when PostgreSQL initializes a new, empty data directory. If you already have a `postgres_data` volume from an earlier run, back it up and apply the migration as the PostgreSQL administrator before starting the updated web/worker services:

```bash
docker compose exec -T postgres psql -U postgres -d search4cure < postgres-migrations/001_add_ingestion_role.sql
```

The migration reads `POSTGRES_INGEST_PASSWORD` from the PostgreSQL container environment, creates/rotates the restricted worker role and grants only the required privileges. Do not delete a volume to make the init script run; that would destroy its data.

## 4. Production deployment

Do not expose Uvicorn directly to the Internet. The production profile places Caddy in front of FastAPI, and Uvicorn trusts forwarded client headers only from Caddy's static Docker IP (`CADDY_PROXY_IP`). The proxy network subnet is configurable with `WEB_PROXY_SUBNET` and defaults to `10.250.240.0/24`; choose another unused private subnet if it overlaps a Docker or host network. Keep the web port bound to `127.0.0.1:8000` and do not expose the app container directly. Correct client IP forwarding is important for per-IP login/OIDC rate limits and audit metadata.

Set at least:

```dotenv
APP_ENV=production
PUBLIC_ORIGIN=https://your-real-host.example
CADDY_DOMAIN=your-real-host.example
ALLOWED_HOSTS=your-real-host.example
COOKIE_SECURE=true
OIDC_ENABLED=true
OIDC_REQUIRE_MFA=true
LOCAL_PASSWORD_LOGIN_ENABLED=false
OIDC_REDIRECT_URI=https://your-real-host.example/auth/oidc/callback
```

Before production, pin **all container images by immutable digest** rather than relying on mutable tags. Compose supports overrides via `PYTHON_IMAGE`, `POSTGRES_IMAGE`, `REDIS_IMAGE` and `OLLAMA_IMAGE`. Scan images and dependencies, use a secret manager, restrict outbound network access, encrypt and test backups, and patch regularly. The web container requires outbound access for the explicit arXiv/NCBI import feature; restrict it at the network layer to the extent your environment allows. Ollama needs outbound access only to pull model weights; remove that access after downloading models if your deployment allows it.

Keep all six A2A transport credentials and MCP scope-signing secrets unique. A specialist must never receive an MCP signing secret or another specialist's A2A token; only the web Coordinator and the matching MCP server hold a given MCP signing secret. Keep all agent and MCP ports private. Do not add MCP containers or other untrusted services to the private MCP networks.

## 5. Administrator password rotation

Set `BOOTSTRAP_ADMIN_EMAIL` and a new `BOOTSTRAP_ADMIN_PASSWORD` in `.env`. Recreate the web container so it receives the updated environment, then run the rotation command:

```bash
docker compose up -d --no-deps --force-recreate web
docker compose exec web python -m app.security.create_admin
```

The command re-hashes the password and deletes all existing sessions for the administrator. Sign in again with the new password. Do not use this command to create additional admin accounts; this release is intended for one administrator only.

## 6. Tests and dependency checks

For local development, install the test tools and run:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
python -m compileall -q app tests
pytest -m "not integration" -q
pip-audit -r requirements.txt
```

The live integration test exercises login + CSRF, PDF/image/CSV upload, Redis queue, malware scan and worker, embeddings + PostgreSQL persistence, Coordinator → A2A → MCP → Article/Image/Tabular retrieval, draft persistence, and human approval. Start Compose and pull the local models first. In a separate shell, make the test identity and same-origin values available as environment variables (do not commit them), then run:

```bash
SEARCH4CURE_E2E=1 SEARCH4CURE_BASE_URL=http://localhost:8000 SEARCH4CURE_ORIGIN=http://localhost:8000 SEARCH4CURE_E2E_EMAIL="$SEARCH4CURE_E2E_EMAIL" SEARCH4CURE_E2E_PASSWORD="$SEARCH4CURE_E2E_PASSWORD" pytest -m integration -q tests/integration/test_full_research_flow.py
```

Set `SEARCH4CURE_E2E_INGEST_TIMEOUT` to increase the worker wait in seconds. This test invokes real local models and can take several minutes; it is not mocked. `tests/load/chat.js` is a small k6 smoke-load script; use only in a controlled non-production environment and stay below configured user rate limits.

Run the Compose configuration check before deployment. After changes, rebuild and repeat the tests and dependency/image scans. See [docs/enterprise-deployment-and-evaluation.md](docs/enterprise-deployment-and-evaluation.md) for retrieval-quality scoring, monitoring, citation behavior, and the private-cloud/HA target architecture.

### Observability and evaluation

- Prometheus: scrape `/internal/metrics` with `Authorization: Bearer <METRICS_TOKEN>` from a private monitoring network. The route remains unavailable until `METRICS_TOKEN` is configured; metrics include request, coordinator, specialist, and LiteLLM model duration/outcome series.
- Traces: set `OTEL_EXPORTER_OTLP_ENDPOINT` to the private OTLP/HTTP collector URL; traces are not exported when it is empty.
- Retrieval quality: prepare a de-identified JSONL gold set with queries and relevant page UUIDs; run `python -m app.services.evaluate_retrieval --dataset <gold.jsonl> --user-id <authorized-user-uuid>` in the configured app environment.

ADK conversation sessions now use `DatabaseSessionService` with async PostgreSQL persistence. History survives web restarts, is scoped to the auth session, and is removed on logout/session rotation or scheduled expiry cleanup. Back up the database before upgrading Google ADK; follow upstream session-schema migration guidance for version changes.

## 7. Architecture

```mermaid
flowchart TB
  researcher[Researcher / browser]
  caddy[Caddy HTTPS ingress<br/>production profile only]
  web[FastAPI web app<br/>login, CSRF, uploads, chat, approval]
  appdb[(PostgreSQL + pgvector<br/>documents, page text, image paths,<br/>SBERT/CLIP vectors, datasets, reviews)]
  adkdb[(ADK session tables<br/>same PostgreSQL database<br/>asyncpg / DatabaseSessionService)]
  redis[(Redis<br/>rate limits + ingestion queue)]
  quarantine[(Quarantined uploads<br/>shared storage volume)]
  pages[(Rendered page images<br/>shared storage volume)]
  clamav[ClamAV malware scanner]
  worker[Ingestion worker<br/>PDF / image / CSV / XLSX / JSON]
  embed[Local embedding models<br/>MiniLM / SBERT + CLIP]
  ollama[Ollama local model service<br/>Qwen coordinator and specialist inference]

  subgraph a2a[Private A2A specialist network]
    article_agent[Article Agent]
    image_agent[Image Agent]
    tabular_agent[Tabular Agent]
  end

  subgraph mcp[Private MCP retrieval network]
    article_mcp[Article MCP<br/>page text semantic search]
    image_mcp[Image MCP<br/>CLIP figure search]
    tabular_mcp[Tabular MCP<br/>dataset / row search]
  end

  metrics[Prometheus scrape endpoint<br/>Bearer token protected]
  otel[Optional OTLP trace collector]

  researcher -->|HTTPS in production, localhost in development| caddy
  caddy -->|reverse proxy| web
  researcher -.->|local development without Caddy| web

  web -->|DB writes: users, jobs, reviews| appdb
  web -->|persistent agent conversation history| adkdb
  web -->|rate limits + enqueue job| redis
  web -->|quarantine upload| quarantine
  web -->|local inference| ollama
  web -->|page/dataset embeddings| embed

  redis -->|dequeue job| worker
  quarantine --> worker
  worker -->|scan before parsing| clamav
  worker -->|parse, render, embed, store records| appdb
  worker -->|persist rendered PDF page images| pages
  worker -->|local embedding inference| embed

  web -->|unique bearer token + signed user scope| article_agent
  web -->|unique bearer token + signed user scope| image_agent
  web -->|unique bearer token + signed user scope| tabular_agent
  article_agent -->|MCP tool call + signed scope| article_mcp
  image_agent -->|MCP tool call + signed scope| image_mcp
  tabular_agent -->|MCP tool call + signed scope| tabular_mcp

  article_mcp -->|content-read-only role + RLS| appdb
  image_mcp -->|content-read-only role + RLS| appdb
  tabular_mcp -->|tabular-read-only role + RLS| appdb
  article_mcp -->|read page images when needed| pages
  image_mcp -->|read page images for visual retrieval| pages
  article_agent -->|model inference| ollama
  image_agent -->|model inference| ollama
  tabular_agent -->|model inference| ollama

  web -.->|latency / request metrics| metrics
  web -.->|traces when OTLP configured| otel
  article_agent -.-> ollama
```

The diagram represents the current private Docker Compose design, not an already deployed cloud or high-availability topology. PostgreSQL Row-Level Security and signed user scope restrict retrieval to the authenticated owner. MCP services use read-only database roles and expose narrow search/schema tools—not arbitrary SQL, shell, or Python execution. PDF page images are persisted in the shared storage volume; the database stores their paths and page-level metadata/vectors. The Compose volume is writable by the web/ingestion path and mounted read-only in Article/Image MCP. Embedding model caches are separated by service. In production, Caddy provides HTTPS ingress; in local development, the browser reaches the web service on `http://localhost:8000`.

## 8. Remaining limitations

- Single administrator only; no tenant separation, public signup, user roles or external identity provider.
- MCP HTTP endpoints do not implement OAuth; their protection is private network segmentation. Never publish them.
- A2A uses audience-specific static bearer secrets; protect and rotate them. For deployments with a larger threat model, use service identity/OAuth or mTLS.
- Local model prompts and retrieved PDFs/data can still contain prompt injection. The agents are instructed to treat retrieved content as untrusted evidence, and no shell/general-purpose execution tools are exposed. This is not a complete prompt-injection defence.
- Ollama is attached to several model networks so the agents can call the same local model server. Keep that container trusted and patched; for stronger isolation, deploy separate model endpoints or a separately policy-enforced inference gateway.
- No live integration test has been performed against your actual Docker host, Postgres data, models, reverse proxy, TLS setup or backups here. Do not treat this package as production-certified.
- Compose is a single-host private deployment. HA, cloud deployment, GPU serving capacity and failure recovery are design targets, not implemented or load-tested guarantees; use the deployment guidance linked above and validate against the target platform.
- This is a research discovery prototype, not a diagnostic, treatment or clinical decision-support system.

## Security and production configuration

See [`SECURITY.md`](SECURITY.md) for the security baseline, implementation notes, production checklist, threat assumptions and operational runbooks. The development `.env.example` intentionally enables local password login and HTTP for localhost only. A production deployment must enable OIDC with an identity-provider MFA claim, disable local password login, use the Caddy HTTPS profile, set explicit retention periods and keep ClamAV scanning enabled.

The production ingress command is `docker compose --profile production up -d --build` after configuring DNS, the identity provider, Caddy domain and secrets. Do not expose the FastAPI port, A2A agent ports, MCP ports, PostgreSQL, Redis or the ClamAV TCP socket directly to the public Internet.
