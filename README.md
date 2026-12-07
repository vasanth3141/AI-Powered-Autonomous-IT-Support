# AI-Powered IT Support & Root Cause Analysis Agent

An end-to-end IT operations and Site Reliability Engineering (SRE) assistant that ingests multi-format logs, redacts secrets/PII before LLM calls, classifies and groups incidents, investigates ranked root-cause hypotheses with evidence, retrieves troubleshooting runbooks via RAG with code-validated citations, enforces human-in-the-loop approval for system-changing actions, and evaluates itself with a quantitative benchmark suite.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Incident Command Center<br/>(frontend/app.py + app_pages/)"] -->|HTTP + JWT| API["FastAPI REST API<br/>(RBAC + slowapi + Async Jobs)"]
    API --> WF["9-Node LangGraph Workflow<br/>(backend/agents/incident_workflow.py)"]
    subgraph NODES["Workflow Nodes"]
        N1["1. Validate"] --> N2["2. Parse & Redact"]
        N2 --> N3["3. Classify (Hybrid)"]
        N3 --> N4["4. RCA (LLM)"]
        N4 --> N5["5. RAG Retrieve"]
        N5 --> N6["6. Recommend (LLM)"]
        N6 --> N7["7. Verify (LLM)"]
        N7 -->|fail: retry once| N6
        N7 -->|pass / flagged| N8["8. Human Approval Gate"]
        N8 --> N9["9. Persist & Report"]
    end
    WF --> LLM["LLMProvider<br/>(MockLLMProvider / GeminiProvider)"]
    WF --> RAG["RAG Engine<br/>(ChromaDB + Injection Defenses)"]
    API --> DB[("PostgreSQL / SQLite<br/>(SQLAlchemy 2.x + Alembic)")]
```

### Core Engineering Highlights
- **Log Intelligence Engine (`backend/services/`):** Pluggable `LogParserRegistry` (`JsonLogParser`, `PythonTracebackParser`, `PlainTextLogParser`), UTC timestamp normalization, pattern deduplication, incident grouping, and `LogRedactor` scrubbing JWTs, Bearer tokens, DB DSN passwords, API keys, emails, SSNs, and cards *before* LLM calls or database persistence.
- **Hybrid Classification & RCA:** Deterministic rules classify known failures in `< 1 ms`; only ambiguous/low-confidence logs invoke the LLM fallback. `RootCauseAnalyzer` enforces `is_confirmed=False`, caps unverified confidence (`<= 0.95`), and outputs ranked hypotheses, missing telemetry, and read-only verification steps.
- **Grounded RAG & Prompt-Injection Defenses (`backend/rag/`):** `.pdf`, `.txt`, and `.md` ingestion, overlap chunking, ChromaDB vector persistence (with delete/update vector sync), `<UNTRUSTED_DOCUMENT>` framing, prompt-injection detection, and code-enforced citation allowlisting (`validate_citations()`).
- **Human-in-the-Loop Allowlist (`backend/services/approval_service.py`):** Nothing executes automatically. System-changing actions require `approver` JWT RBAC sign-off and run strictly through a simulated/read-only allowlist (`check_db_connection`, `restart_service`, `clear_cache`, `update_config`).
- **Offline-First & Testable:** Runs 100% offline with `MockLLMProvider` + `DeterministicMockEmbedder`, or switches to live Google Gemini (`google-genai`) via `.env`.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 (type hints throughout) |
| API & Validation | FastAPI, Pydantic v2, Uvicorn, `slowapi`, `PyJWT`, `bcrypt` |
| Orchestration | LangGraph (`StateGraph`, conditional retry routing, `interrupt`) |
| LLM & Embeddings | `google-genai` (`GeminiProvider` + `MockLLMProvider`), ONNX `all-MiniLM-L6-v2` / `DeterministicMockEmbedder` |
| Vector Store | ChromaDB (persistent local volume) |
| Database & Migrations | SQLAlchemy 2.x, Alembic, PostgreSQL 16 (`psycopg3`) / SQLite |
| Frontend | Streamlit + Plotly |
| Testing & DevOps | Pytest, HTTPX `TestClient`, Streamlit `AppTest`, Docker, Docker Compose, GitHub Actions |

---

## Quick Start (Windows PowerShell — Local)

```powershell
# 1. Create and activate virtual environment (Python 3.12 via uv)
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
uv pip install -r requirements.txt

# 3. Configure environment (defaults to offline MockLLMProvider)
Copy-Item .env.example .env

# 4. Initialize database schema via Alembic
.\.venv\Scripts\python.exe -m alembic upgrade head

# 5. (Optional) Seed sample runbooks and incidents
.\.venv\Scripts\python.exe -m scripts.seed_database

# 6. Start FastAPI backend (Terminal 1 — OpenAPI docs at http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload

# 7. Start Streamlit Command Center (Terminal 2 — http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

**Default local demo accounts** (overridable via `AUTH_DEV_PASSWORD`):
- `approver` / `DevPass123!` (full access including `/actions/{id}/approve` and `/reject`)
- `analyst` / `DevPass123!` (log analysis, incident status, knowledge uploads)
- `viewer` / `DevPass123!` (read-only access)

---

## Quick Start (Docker Compose)

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose exec backend python -m scripts.seed_database
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for verified 2026 free-tier hosting limits (Neon + Railway / Render) and production deployment notes.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development`, `test`, or `production` |
| `LLM_PROVIDER` | `mock` | `mock` (offline) or `gemini` |
| `GEMINI_API_KEY` | *(empty)* | Required only when `LLM_PROVIDER=gemini` or `EMBEDDING_PROVIDER=gemini` |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model identifier |
| `LLM_TIMEOUT_SECONDS` | `30` | Request timeout in seconds |
| `LLM_MAX_RETRIES` | `3` | Exponential backoff retry count |
| `EMBEDDING_PROVIDER` | `mock` | `mock`, `local` (ONNX MiniLM), or `gemini` |
| `DATABASE_URL` | `sqlite:///./storage/app.db` | SQLAlchemy URL (`postgresql://...` auto-normalized to `postgresql+psycopg://`) |
| `CHROMA_PERSIST_DIR` | `./storage/chroma` | Persistent ChromaDB directory |
| `JWT_SECRET_KEY` | *(placeholder)* | HS256 signing secret (`>= 32` chars recommended) |
| `AUTH_DEV_PASSWORD` | `DevPass123!` | Local dev password for seeded RBAC accounts |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend URL used by Streamlit |

---

## API Endpoints (`/api/v1`)

| Method & Path | Role Required | Purpose |
|---|---|---|
| `GET /api/v1/health` | Public | API, LLM mode, and DB health probe |
| `POST /api/v1/auth/login` | Public | Authenticate and issue JWT Bearer token |
| `POST /api/v1/incidents/analyze` | `analyst`, `approver` | Queue 9-node LangGraph analysis (`202` + `job_id`) |
| `POST /api/v1/incidents/upload` | `analyst`, `approver` | Upload `.log`/`.txt`/`.json` file for async analysis |
| `GET /api/v1/jobs/{job_id}` | Any authenticated | Poll async analysis status and result |
| `GET /api/v1/incidents` | Any authenticated | Paginated, filtered incident listing |
| `GET /api/v1/incidents/{incident_id}` | Any authenticated | Full incident detail, trace, citations, approvals |
| `PATCH /api/v1/incidents/{incident_id}/status` | `analyst`, `approver` | Update workflow status |
| `POST /api/v1/knowledge/upload` | `analyst`, `approver` | Upload and index `.pdf`/`.txt`/`.md` runbook |
| `GET /api/v1/knowledge` | Any authenticated | List indexed documents |
| `DELETE /api/v1/knowledge/{document_id}` | `analyst`, `approver` | Delete document metadata and ChromaDB vectors |
| `POST /api/v1/knowledge/search` | Any authenticated | Semantic search with metadata filters |
| `POST /api/v1/knowledge/answer` | Any authenticated | Citation-validated grounded RAG answer |
| `POST /api/v1/assistant/chat` | Any authenticated | Grounded AI assistant chat |
| `POST /api/v1/assistant/chat/stream` | Any authenticated | Grounded SSE token-streaming AI assistant chat |
| `GET /api/v1/actions` | Any authenticated | List proposed actions and approval statuses |
| `POST /api/v1/actions/{action_id}/approve` | `approver` | Approve & execute allowlisted action |
| `POST /api/v1/actions/{action_id}/reject` | `approver` | Reject proposed action |
| `GET /api/v1/audit-logs` | `analyst`, `approver` | Query immutable `audit_log` records |
| `GET /api/v1/metrics/overview` | Any authenticated | Live DB-computed KPIs and distributions |

---

## Testing & Evaluation

```powershell
# Run all unit, integration, API, UI, and security tests
.\.venv\Scripts\python.exe -m pytest

# Run the evaluation benchmark (110 labeled logs + 15 RAG/unanswerable cases)
.\.venv\Scripts\python.exe -m evaluation.evaluate
```

Latest measured evaluation report ([evaluation/reports/latest_report.md](evaluation/reports/latest_report.md), **Mock-Pipeline Mode**):
- **Classification (Test Split, `n=77` of `110`):** `98.70%` accuracy, `98.69%` macro F1, `0.27 ms` p50 latency
- **RAG Retrieval (`n=10` answerable, `n=5` unanswerable, `DeterministicMockEmbedder`):** `100.00%` Recall@3, `0.9500` MRR, `100.00%` unanswerable abstention accuracy (`0.00%` hallucination on unanswerable traps)
- **End-to-End 9-Node Workflow API (`n=10`):** `0.00%` error rate, `68.88 ms` p50 / `126.5 ms` p95 latency

---

## Live Demo Steps (5 Minutes)

1. Start FastAPI (`uvicorn backend.main:app --reload`) and Streamlit (`streamlit run frontend/app.py`).
2. Sign in as `approver` (`DevPass123!`) in the sidebar.
3. Open **Knowledge Base**, upload `data/knowledge_base/mysql_runbook.md`, and verify chunk indexing.
4. Open **Log Analyzer**, load the **Auth Failure (With Redacted Secret Demo)** or **MySQL Connection Refused** preset, click **Analyze Pasted Logs**, and inspect redaction count, ranked hypotheses, and runbook citations.
5. Open **Overview** to view live DB KPIs, the AI Hypothesis Banner, the Plotly 9-node workflow graph, and click **Approve** on the pending allowlisted action.
6. Open **Settings & Audit** to verify the immutable audit trail recorded login, upload, analysis, and approval events.

---

## Limitations & Future Work

- **Mock vs. Live Gemini Evaluation:** Offline CI/tests use `MockLLMProvider` and `DeterministicMockEmbedder`, which validate deterministic rules, parsing, retrieval wiring, and schema/citation guards rather than live LLM reasoning quality. Running `evaluation.evaluate` with `LLM_PROVIDER=gemini` and `EMBEDDING_PROVIDER=local` measures live model quality.
- **Simulated Action Execution:** For safety, allowlisted remediation handlers execute simulated/read-only diagnostics rather than mutating production infrastructure.
- **Docker Local Execution:** Docker Desktop was not installed on the local development machine; `docker-compose.yml` and `.github/workflows/ci.yml` were schema-validated via pytest and designed for Linux/CI execution.
- **Future Work:** Live Gemini evaluation benchmark run and statistical anomaly detection over rolling log windows.
