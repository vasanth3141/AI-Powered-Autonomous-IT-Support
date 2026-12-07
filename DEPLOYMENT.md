# Deployment & Hosting Guide

## 1. Local Full-Stack Deployment (Docker Compose)

Prerequisites: Docker Desktop (or Docker Engine + Compose v2).

```powershell
# 1. Copy environment template and customize secrets (JWT_SECRET_KEY, optional GEMINI_API_KEY)
Copy-Item .env.example .env

# 2. Build and start PostgreSQL, FastAPI backend (runs Alembic migrations), and Streamlit UI
docker compose up --build -d

# 3. Verify health checks
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
```

- **FastAPI Docs:** `http://127.0.0.1:8000/docs`
- **Streamlit Command Center:** `http://127.0.0.1:8501`
- **Persistent Volumes:** `postgres_data` (PostgreSQL 16) and `chroma_data` (`/app/storage/chroma`)

*(Optional)* Seed sample runbooks and sample incidents inside the backend container:
```powershell
docker compose exec backend python -m scripts.seed_database
```

---

## 2. Verified Free-Tier Cloud Hosting Analysis (2026)

Per project policy, no live demo URL is promised until limits are tested on the target host. Below are the verified 2026 free-tier constraints for running **both FastAPI + Streamlit + PostgreSQL + ChromaDB**:

| Platform | Database / Storage Persistence | Sleep / Compute Limits | Can Run FastAPI + Streamlit? | Fit & Risks |
|---|---|---|---|---|
| **Neon (Postgres)** | **1 GB/project** (no 30-day deletion); 100 CU-hours/mo | Scales to zero when idle (~hundreds ms cold wake) | DB only | **Best free Postgres** because it does not expire after 30 days. |
| **Railway Free Plan** | 1 volume (**0.5 GB**) + $5/mo free credit | Sleeps after **5–10 min** inactivity; 1 project, up to 3 services, **0.5 GB RAM / 1 vCPU** per service | Yes (2 web services + volume within $5/mo credit) | **Best all-in-one container host**, but 512 MB RAM is tight for local ONNX embeddings; use `EMBEDDING_PROVIDER=gemini` in cloud free tier. |
| **Render Free Tier** | Free Postgres **expires & deletes after 30 days** (+14d grace); **no persistent disk** on free web services | Web services sleep after **15 min** inactivity (~30–60s cold start) | Yes (2 web services), but ChromaDB disk resets on every redeploy | Pair **Render Web Services** with **Neon Postgres** (not Render Postgres) and run `scripts/ingest_documents.py` on boot if Chroma is empty. |
| **Fly.io Free Plan** | $5/mo credit (requires credit card); 1 dev Postgres + max 3 machines | Bills continuously unless `auto_stop_machines` enabled; 256–512 MB RAM tight | Yes, with care to stay under $5/mo | Requires credit card upfront; risks Pay-As-You-Go overage if machines stay awake. |
| **Hugging Face Spaces** | Free tier limited to Static HTML or 2 ZeroGPU Gradio Spaces | Custom Docker / Streamlit Spaces generally require PRO | Not on free tier | Not recommended for multi-container FastAPI + Streamlit + Postgres. |

### Recommended Free Deployment Architecture (Render + Neon)
This repo includes a [`render.yaml`](render.yaml) Blueprint that deploys **both** `itsupport-api` (FastAPI) and `itsupport-ui` (Streamlit) on Render Free Tier, wired via `itsupport-api`'s public `RENDER_EXTERNAL_URL` (required on Render free tier because private `hostport` networking is disabled on free web services), paired with **Neon** free PostgreSQL:

1. **Create a free Neon PostgreSQL database** at [neon.tech](https://neon.tech):
   - Create a project -> click **Connect** -> copy the **Connection string** (starts with `postgresql://...`).
2. **Deploy via Render Blueprint** at [dashboard.render.com](https://dashboard.render.com):
   - Click **New +** -> **Blueprint** -> select your GitHub repository (`vasanth3141/AI-Powered-Autonomous-IT-Support`).
   - When prompted for `sync: false` environment variables on `itsupport-api`:
     - **`DATABASE_URL`**: paste your Neon `postgresql://...` connection string.
     - **`AUTH_DEV_PASSWORD`**: choose a strong password for signing into the Streamlit UI (`approver` / `analyst` / `viewer`).
   - Click **Deploy Blueprint** (`JWT_SECRET_KEY` is auto-generated, `alembic upgrade head` creates tables on Neon, and `python -m scripts.ingest_documents` seeds runbooks into ChromaDB on boot).
3. **Open your live Streamlit UI** from the `itsupport-ui` service URL (`https://<your-ui>.onrender.com`). Note: on the first load after 15 min idle, allow ~40–60s for Render's free container cold wake (`API_REQUEST_TIMEOUT=60` is preconfigured).
4. *(Optional)* **Enable live Google Gemini**: in the `itsupport-api` **Environment** tab on Render, add `GEMINI_API_KEY`, and change `LLM_PROVIDER=gemini` and `EMBEDDING_PROVIDER=gemini` (keeps container RAM under 512 MB; do not use `EMBEDDING_PROVIDER=local` on 512 MB free instances).
