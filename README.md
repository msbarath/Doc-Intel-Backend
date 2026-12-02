# Doc-Intel Backend

The FastAPI async backend for the **Intelligent Document Intelligence & Research Assistant** platform. Handles document ingestion, OCR, vector indexing, cited Q&A, cross-document comparison, knowledge-graph extraction, and research-gap synthesis.

> **Frontend repo:** The React/TypeScript UI lives separately and is deployed on [Vercel](https://vercel.com). This repo is the backend only, deployed on [Render](https://render.com).

---

## Table of Contents

- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [API Endpoints](#api-endpoints)
- [Architecture & Key Decisions](#architecture--key-decisions)
- [Environment Variables](#environment-variables)
- [Local Development](#local-development)
- [Database Migrations](#database-migrations)
- [Background Workers](#background-workers)
- [Testing](#testing)
- [Linting & Type Checking](#linting--type-checking)
- [Deployment (Render)](#deployment-render)
- [Security Model](#security-model)
- [Health & Observability](#health--observability)

---

## Tech Stack

| Category | Library / Tool | Version |
|---|---|---|
| Web Framework | FastAPI | ≥0.110 |
| Language | Python | 3.12 |
| ASGI Server | Uvicorn + Gunicorn | ≥0.27 / ≥21.2 |
| Settings | Pydantic v2 + pydantic-settings | ≥2.6 / ≥2.1 |
| ORM | SQLAlchemy 2.0 async | ≥2.0 |
| Migrations | Alembic | ≥1.13 |
| Database (prod) | PostgreSQL 16 via asyncpg | ≥0.29 |
| Database (standalone) | SQLite via aiosqlite | ≥0.19 |
| Task Queue | Celery + Redis broker | ≥5.3 |
| Cache / Broker | Redis | ≥5.0 |
| Vector Store | Qdrant | ≥1.7 |
| Object Storage | S3 / MinIO via boto3 | ≥1.34 |
| PDF Parsing | pypdf + pdf2image + Tesseract OCR | ≥4.0 |
| DOCX Parsing | python-docx | ≥1.1 |
| Embeddings | sentence-transformers (worker) | ≥2.5 |
| LLM | Groq (OpenAI-compatible) | — |
| Auth | Argon2id + PyJWT | ≥23.1 / ≥2.8 |
| Rate Limiting | SlowAPI | ≥0.1.9 |
| Logging | structlog | ≥24.1 |
| Metrics | prometheus-client | ≥0.20 |
| Linting | Ruff | ≥0.2 |
| Type Checking | mypy (strict) | ≥1.8 |
| Testing | pytest + pytest-asyncio | ≥8.0 / ≥0.23 |

---

## Project Structure

```
backend/
├── app/
│   ├── api/
│   │   └── v1/
│   │       ├── router.py           # Mounts all v1 sub-routers
│   │       ├── auth.py             # Login, register, refresh, logout, me, sessions, OAuth
│   │       ├── documents.py        # Upload, list, get, delete, export, process, presign
│   │       ├── query.py            # Cited Q&A (async job + poll)
│   │       ├── compare.py          # Table comparison + clause diff
│   │       ├── synthesis.py        # Research gap synthesis
│   │       ├── graph.py            # Entity extraction + graph neighbourhood
│   │       ├── activity.py         # Audit log feed
│   │       ├── preferences.py      # User preferences CRUD
│   │       ├── admin.py            # Admin-only endpoints (seed, metrics)
│   │       └── common.py           # Shared dependency helpers
│   ├── core/
│   │   ├── settings.py             # Pydantic v2 settings (fail-fast validation)
│   │   ├── dependencies.py         # FastAPI dependency injectors (current_user, db, etc.)
│   │   ├── security.py             # Argon2id hashing, JWT sign/verify
│   │   ├── cookies.py              # httpOnly refresh cookie helpers
│   │   ├── middleware.py           # Request ID, security headers, CORS
│   │   ├── exceptions.py           # Global exception handlers
│   │   ├── rate_limit.py           # SlowAPI per-route limiters
│   │   ├── logging.py              # structlog configuration
│   │   └── metrics.py              # Prometheus counter/histogram setup
│   ├── db/
│   │   ├── session.py              # Async engine factory, session maker, health checks
│   │   ├── seed.py                 # Optional admin seed script
│   │   └── migrations/             # Alembic migration chain
│   │       ├── env.py
│   │       ├── script.py.mako
│   │       └── versions/           # Numbered migration files
│   ├── models/                     # SQLAlchemy ORM models
│   │   ├── base.py                 # Declarative base + UUID PK mixin
│   │   ├── user.py                 # User (email, argon2 hash, name)
│   │   ├── document.py             # Document (status, storage key, metadata)
│   │   ├── chunk.py                # Text chunk (page ref, embedding id)
│   │   ├── graph.py                # Graph entity + edge
│   │   ├── activity.py             # Audit log entry
│   │   ├── refresh_token.py        # Rotating refresh JWT record
│   │   └── password_reset.py       # Single-use reset token
│   ├── schemas/                    # Pydantic v2 request/response schemas
│   │   ├── auth.py
│   │   ├── documents.py
│   │   ├── chunks.py
│   │   ├── query.py
│   │   ├── compare.py
│   │   ├── synthesis.py
│   │   ├── graph.py
│   │   ├── activity.py
│   │   └── preferences.py
│   ├── services/                   # Business logic layer
│   │   ├── auth_service.py         # Register, login, refresh, logout, password reset
│   │   ├── document_service.py     # Upload orchestration, presign, complete, export
│   │   ├── processing_service.py   # OCR, chunking, embedding, vector upsert pipeline
│   │   ├── qa_service.py           # RAG retrieval + Groq grounded answering
│   │   ├── compare_service.py      # Cross-document table + diff logic
│   │   ├── synthesis_service.py    # Research gap synthesis
│   │   ├── graph_service.py        # Entity/edge persistence + neighbourhood query
│   │   ├── vector_service.py       # Qdrant collection management + search
│   │   ├── storage_service.py      # S3/MinIO put/get/delete + local fallback
│   │   ├── activity_service.py     # Audit log writes + paginated reads
│   │   ├── mail_service.py         # Password reset email (dev-inbox / SMTP / none)
│   │   ├── preferences_service.py  # User preferences read/write
│   │   └── google_oauth.py         # Google OAuth2 code exchange
│   ├── rag/                        # RAG pipeline components
│   │   ├── extraction.py           # PDF/DOCX/TXT/image text extraction
│   │   ├── chunking.py             # Semantic + fixed-size chunking strategies
│   │   ├── embeddings.py           # sentence-transformers embed + hash fallback
│   │   ├── retriever.py            # Qdrant hybrid search + MMR reranking
│   │   ├── reranker.py             # Cross-encoder reranking
│   │   ├── citations.py            # Citation marker injection into answers
│   │   ├── graph_extract.py        # LLM-driven entity/relation extraction
│   │   └── prompts.py              # Prompt templates for Q&A, synthesis, graph
│   ├── llm/
│   │   ├── provider.py             # LLM client factory (Groq)
│   │   └── groq.py                 # Groq OpenAI-compatible async client
│   ├── workers/
│   │   ├── celery_app.py           # Celery app + eager-mode toggle for standalone
│   │   └── tasks.py                # process_document task (OCR → chunk → embed → index)
│   └── main.py                     # FastAPI app factory, lifespan, health, metrics, SPA fallback
├── tests/
│   ├── api/v1/                     # Route-level integration tests
│   ├── core/                       # Settings, security, rate-limit unit tests
│   ├── eval/                       # RAG evaluation harness
│   ├── workers/                    # Celery task tests
│   ├── conftest.py                 # Shared fixtures (async client, test DB, mocks)
│   ├── test_spa_fallback.py        # Standalone SPA route fallback tests
│   └── test_startup_requeue.py     # Stuck-upload requeue on startup tests
├── .env.example                    # Environment variable template
├── .gitignore
├── alembic.ini                     # Alembic config (points to app/db/migrations)
├── pyproject.toml                  # Project metadata, dependencies, tool config
├── requirements.txt                # pip install -e . (editable install)
└── run.py                          # Entry point: uvicorn (standalone) or gunicorn (hosted)
```

---

## API Endpoints

All routes are prefixed with `/api/v1`.

### Auth (`/auth`)

| Method | Path | Description |
|---|---|---|
| `POST` | `/auth/register` | Create a new user account |
| `POST` | `/auth/login` | Email + password login; sets httpOnly refresh cookie |
| `POST` | `/auth/refresh` | Rotate refresh token; returns new access token |
| `POST` | `/auth/logout` | Revoke refresh token; clears cookie |
| `GET` | `/auth/me` | Return current user profile |
| `POST` | `/auth/forgot-password` | Send password reset email |
| `POST` | `/auth/reset-password` | Consume reset token; set new password |
| `GET` | `/auth/sessions` | List active refresh token sessions |
| `GET` | `/auth/google` | Initiate Google OAuth2 flow |
| `GET` | `/auth/google/callback` | Handle Google OAuth2 callback |

### Documents (`/documents`)

| Method | Path | Description |
|---|---|---|
| `POST` | `/documents` | Upload a document (streamed, no RAM buffering) |
| `POST` | `/documents/presign` | Get a presigned S3 PUT URL for large files |
| `POST` | `/documents/complete` | Confirm presigned upload; trigger processing |
| `GET` | `/documents` | List all documents for the current user |
| `GET` | `/documents/{id}` | Get document metadata |
| `GET` | `/documents/{id}/status` | Poll processing status |
| `GET` | `/documents/{id}/chunks` | List extracted text chunks |
| `GET` | `/documents/{id}/export` | Export document as JSON or plain text |
| `POST` | `/documents/{id}/process` | Re-trigger processing pipeline |
| `DELETE` | `/documents/{id}` | Delete document + storage + vectors |

### Query (`/query`)

| Method | Path | Description |
|---|---|---|
| `POST` | `/query/ask` | Submit a cited Q&A question (async job) |
| `GET` | `/query/status` | Poll job status + retrieve answer when ready |

### Compare (`/compare`)

| Method | Path | Description |
|---|---|---|
| `POST` | `/compare/table` | Generate a comparison table across documents |
| `POST` | `/compare/diff` | Clause-level diff between two documents |

### Synthesis (`/synthesis`)

| Method | Path | Description |
|---|---|---|
| `POST` | `/synthesis/research-gaps` | Synthesise research gaps across selected documents |

### Graph (`/graph`)

| Method | Path | Description |
|---|---|---|
| `POST` | `/graph/extract` | Extract entities and relations from a document |
| `GET` | `/graph/entities` | List all entities for the current user |
| `GET` | `/graph/entities/{id}/neighborhood` | Get entity + connected neighbours |

### Activity (`/activity`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/activity` | Paginated audit log for the current user |

### Preferences (`/preferences`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/preferences` | Get user preferences |
| `PUT` | `/preferences` | Update user preferences |

### System

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Full dependency health check (Postgres, Redis, Qdrant, S3) |
| `GET` | `/ready` | Readiness probe (critical deps only: Postgres + Redis) |
| `GET` | `/metrics` | Prometheus metrics (auth-gated in staging/prod) |

---

## Architecture & Key Decisions

### Fail-fast settings validation
`app/core/settings.py` uses Pydantic v2 `BaseSettings` with nested models and `__` delimiter. Every required variable is validated at import time — the process refuses to start rather than failing at request time. Placeholder secrets (`change_me`, `placeholder`, etc.) are explicitly rejected in `staging`/`prod`.

### Two-token auth (memory + httpOnly cookie)
- **Access token** (15 min): short-lived JWT returned in the response body, stored in memory by the frontend. Never in `localStorage`.
- **Refresh token** (7 days): long-lived JWT stored exclusively in an `httpOnly SameSite` cookie. JavaScript cannot read it. Rotation is atomic — the old token is revoked before the new one is issued.
- **Argon2id** password hashing (not bcrypt): time cost 2, memory 19 MiB, parallelism 1.

### Async-first
All database, Redis, Qdrant, and S3 calls are async. The SQLAlchemy engine uses `asyncpg` in production and `aiosqlite` in standalone mode. No blocking I/O on the event loop.

### Standalone mode (`APP__STANDALONE=true`)
Zero-dependency single-process mode for local development and demos:
- SQLite instead of PostgreSQL
- File-backed Qdrant (no separate server)
- Local filesystem instead of S3/MinIO
- Celery tasks run eagerly in-process (no Redis broker)
- Frontend `dist/` served from the same process

### Multi-worker production scaling
`run.py` detects `APP__STANDALONE=false` on POSIX and `exec`s into `gunicorn` with `UvicornWorker`. Worker count defaults to `min(4, max(2, cpu_count))` or is set via `WEB_CONCURRENCY`. Render's `$PORT` is honoured automatically.

### Stuck-upload recovery
On every startup, `main.py` scans for documents in `uploaded` or `processing` state (stranded by a crash or deploy restart) and re-enqueues their processing tasks. Processing is idempotent so duplicate enqueues are safe.

### Per-user data isolation
Every database query filters by `user_id`. Qdrant vectors are namespaced per user via collection prefix. S3 keys include the user ID. A user can never read or modify another user's data.

### Presigned S3 uploads
Large files bypass the API entirely: `POST /documents/presign` returns a signed PUT URL; the client uploads directly to S3; `POST /documents/complete` validates magic bytes, zip-bomb check, and encrypted-PDF detection before triggering processing. The API never proxies large file bytes.

---

## Environment Variables

Copy `.env.example` to `.env` and fill in the values:

```bash
cp .env.example .env
```

Variables use a `__` delimiter for nested settings (e.g. `POSTGRES__DSN` maps to `settings.postgres.dsn`).

### Required

| Variable | Description |
|---|---|
| `POSTGRES__DSN` | PostgreSQL DSN: `postgresql+asyncpg://user:pass@host:port/db` |
| `REDIS__DSN` | Redis DSN: `redis://host:port/db` |
| `QDRANT__HOST` | Qdrant server hostname |
| `S3__ENDPOINT` | S3/MinIO endpoint (host:port) |
| `S3__ACCESS_KEY` | S3 access key |
| `S3__SECRET_KEY` | S3 secret key |
| `S3__BUCKET_NAME` | S3 bucket name |
| `AUTH__JWT_SECRET` | 64-char hex secret — generate with `python -c "import secrets; print(secrets.token_hex(32))"` |

### Key Optional

| Variable | Default | Description |
|---|---|---|
| `APP__ENV` | `local` | `local` / `dev` / `staging` / `prod` |
| `APP__STANDALONE` | `false` | `true` for zero-dependency local mode |
| `APP__TRUSTED_PROXIES` | `` | Comma-separated proxy CIDRs (required on Render) |
| `LLM__API_KEY` | — | Groq API key (`gsk_...`). Without it, `/query/ask` returns 503 |
| `LLM__MODEL` | `openai/gpt-oss-120b` | Groq model identifier |
| `CORS__ALLOWED_ORIGINS` | localhost list | JSON array of allowed origins, e.g. `["https://app.vercel.app"]` |
| `AUTH__COOKIE_SAMESITE` | `lax` | Set to `none` for cross-site (Vercel + Render) |
| `AUTH__COOKIE_SECURE` | auto | Set to `true` when `cookie_samesite=none` |
| `MAIL__PROVIDER` | `dev-inbox` | `dev-inbox` / `smtp` / `none` |
| `MAIL__RESET_URL_BASE` | `http://localhost:5173/reset-password` | Frontend reset page URL |
| `METRICS__REQUIRE_AUTH_IN_PROD` | `true` | Gate `/metrics` behind admin token in staging/prod |

> `staging` and `prod` environments refuse to start if any secret still contains `change_me`.

---

## Local Development

### Prerequisites

- Python 3.12 (`python --version`)
- pip ≥ 23

### Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2. Install the package in editable mode (includes all dependencies)
pip install -e ".[standalone,dev]"

# 3. Copy and configure environment
cp .env.example .env
# Edit .env — set APP__STANDALONE=true for zero-dependency local mode
# Generate a JWT secret:
python -c "import secrets; print(secrets.token_hex(32))"

# 4. Start the server
python run.py
```

The API starts at **http://127.0.0.1:8000**.

- Interactive docs: `http://127.0.0.1:8000/docs` (local/dev only)
- Health check: `http://127.0.0.1:8000/health`
- Readiness probe: `http://127.0.0.1:8000/ready`

### Standalone mode

Set `APP__STANDALONE=true` in `.env`. The app uses SQLite, file-backed Qdrant, local filesystem storage, and runs Celery tasks in-process. No external services needed.

---

## Database Migrations

Migrations are managed by Alembic. The migration chain lives in `app/db/migrations/versions/`.

```bash
# Apply all pending migrations
alembic upgrade head

# Create a new migration after changing a model
alembic revision --autogenerate -m "add_column_foo"

# Downgrade one step
alembic downgrade -1

# Show current revision
alembic current
```

On Render, `alembic upgrade head` runs automatically as part of the build command before the server starts.

In standalone mode, `create_all` is called at startup from the ORM metadata — no Alembic needed.

### Seed an admin user (optional)

```bash
# Requires SEED_ADMIN_EMAIL and SEED_ADMIN_PASSWORD in .env
python -m app.db.seed
```

---

## Background Workers

Document processing (OCR → chunking → embedding → Qdrant upsert) runs as a Celery task defined in `app/workers/tasks.py`.

### Standalone / local

Tasks run eagerly in-process — no Redis or separate worker process needed.

### Production (Render)

A separate Celery worker service is defined in `render.yaml`:

```bash
celery -A app.workers.celery_app worker --loglevel=info --concurrency=4
```

The worker installs the `[worker-ml]` extras which include `sentence-transformers` and `PyMuPDF` — kept out of the API image to keep it lean.

### Manual task trigger

```bash
# From the backend directory with the venv active
celery -A app.workers.celery_app call app.workers.tasks.process_document --args='["<document-id>"]'
```

---

## Testing

```bash
# Run all unit tests (excludes integration tests requiring live services)
pytest -m "not integration" -q

# Run with coverage
pytest -m "not integration" --cov=app --cov-report=term-missing -q

# Run a specific test file
pytest tests/api/v1/test_auth.py -v

# Run integration tests (requires live Postgres, Redis, Qdrant, MinIO)
pytest -m integration -v
```

Test markers:
- `integration` — requires live external services (Postgres, Redis, Qdrant, MinIO). Excluded from CI by default.

Fixtures are in `tests/conftest.py` and provide an async test client, in-memory SQLite database, and mocked external services.

---

## Linting & Type Checking

```bash
# Lint with Ruff (fast, replaces flake8 + isort + pyupgrade)
ruff check .

# Auto-fix lint issues
ruff check --fix .

# Format with Ruff
ruff format .

# Check formatting without writing
ruff format --check .

# Type-check with mypy (strict mode)
mypy app
```

Ruff is configured in `pyproject.toml` with rules: `E`, `F`, `I` (isort), `UP` (pyupgrade), `B` (bugbear), `ASYNC`, `S` (bandit), `DTZ` (datetime timezone). `S101` (assert) is ignored for test compatibility.

mypy runs in strict mode (`strict = true`) with `warn_return_any` and `warn_unused_configs`.

---

## Deployment (Render)

The backend is configured for zero-config deployment on Render via `render.yaml` (in the repo root).

### Services defined in `render.yaml`

| Service | Type | Description |
|---|---|---|
| `docintel-api` | Web | FastAPI API server (gunicorn + UvicornWorker) |
| `docintel-worker` | Worker | Celery document processing worker |
| `docintel-postgres` | Database | Managed PostgreSQL 16 |
| `docintel-redis` | Redis | Managed Redis (Celery broker + cache) |

### One-time setup

1. Connect this repo to Render via the dashboard or `render.yaml` blueprint
2. Set the following environment variables in the Render dashboard (marked `sync: false` in `render.yaml`):

   | Variable | Value |
   |---|---|
   | `AUTH__JWT_SECRET` | 64-char hex secret |
   | `CORS__ALLOWED_ORIGINS` | `["https://<your-app>.vercel.app"]` |
   | `APP__TRUSTED_PROXIES` | Render proxy CIDR (check Render docs) |
   | `LLM__API_KEY` | Your Groq API key (`gsk_...`) |
   | `QDRANT__HOST` | Your managed Qdrant host |
   | `QDRANT__API_KEY` | Your Qdrant API key |
   | `S3__ENDPOINT` | Your S3/R2/MinIO endpoint |
   | `S3__BUCKET_NAME` | Your bucket name |
   | `S3__ACCESS_KEY` | Your S3 access key |
   | `S3__SECRET_KEY` | Your S3 secret key |
   | `S3__REGION` | Your S3 region |

3. `POSTGRES__DSN` and `REDIS__DSN` are auto-wired from the managed services — no manual entry needed.

### Build & start commands (auto-configured)

```bash
# Build
cd backend && pip install -e . && alembic upgrade head

# Start (API)
cd backend && python run.py

# Start (Worker)
cd backend && celery -A app.workers.celery_app worker --loglevel=info --concurrency=4
```

### Automatic deploys

Every push to `main` triggers a production redeploy. Alembic migrations run automatically before the new server starts.

---

## Security Model

### Authentication
- **Argon2id** password hashing (time cost 2, memory 19 MiB) — not bcrypt
- **Short-lived access tokens** (15 min JWT) in memory only — never `localStorage`
- **Rotating refresh tokens** in `httpOnly SameSite` cookies — JavaScript cannot read them
- Refresh token rotation is atomic: old token revoked before new one issued
- Concurrent refresh requests collapse onto one (singleflight) to prevent rotation races

### Upload validation
Every uploaded file goes through:
1. Extension allowlist check
2. Magic-bytes validation (file content must match declared type)
3. Zip-bomb detection (compressed ratio check)
4. Encrypted-PDF detection (refuses silently encrypted PDFs that would produce garbage OCR)

### Rate limiting (SlowAPI)
- Default: 60 req/min per client IP
- Upload endpoints: 10 req/min
- Auth endpoints: 5 req/min

### CORS
Wildcard `*` origins are explicitly forbidden. `staging`/`prod` reject `localhost` origins. All origins must be enumerated explicitly.

### Proxy trust
`APP__TRUSTED_PROXIES` must be set explicitly on hosted deployments. Default trusts no proxy headers — clients cannot spoof `X-Forwarded-For` to bypass rate limiting or forge audit log IPs.

### Secrets
Placeholder secrets (`change_me`, `placeholder`, etc.) are rejected at startup in `staging`/`prod`. The `AUTH__JWT_SECRET` validator also rejects common weak patterns.

---

## Health & Observability

### Health endpoint (`GET /health`)

Returns dependency status for Postgres, Redis, Qdrant, and S3 with latency measurements:

```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T00:00:00+00:00",
  "uptime_seconds": 42.3,
  "version": "0.1.0",
  "dependencies": {
    "postgres": { "status": "ok", "latency_ms": 1.2, "message": "postgresql connection ok" },
    "redis":    { "status": "ok", "latency_ms": 0.8, "message": "redis connection ok" },
    "qdrant":   { "status": "ok", "latency_ms": 3.1, "message": "qdrant connection ok" },
    "s3":       { "status": "ok", "latency_ms": 5.4, "message": "s3 connection ok" }
  }
}
```

- `200` when `healthy` or `degraded` (non-critical deps down — still serving traffic)
- `503` when `unhealthy` (Postgres or Redis down — cannot serve)

### Readiness probe (`GET /ready`)

Checks only critical deps (Postgres + Redis). Used by Render's health check path.

### Metrics (`GET /metrics`)

Prometheus exposition format. Auth-gated in `staging`/`prod` (requires admin bearer token). Exposes request counters, latency histograms, and active connection gauges. All path parameters are normalised to `{id}` — no PII in metric labels.

### Structured logging

All logs are emitted as structured JSON via `structlog`. Every request carries a `request_id` (UUID, also returned as `X-Request-ID` response header) for distributed tracing without a vendor dependency.
