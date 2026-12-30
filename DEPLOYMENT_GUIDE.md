# ShiftGuard — Deployment & Reproducibility Guide

> **Note on Verification:** Docker deployment configs (`Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `frontend/nginx.conf`, `frontend/vercel.json`) were created and audited against the app configuration, but container builds/cloud deployments have not been run in this environment. Verify builds locally before production hosting.

---

## 1. Local Development & Fresh-Clone Reproduction (Windows PowerShell)

Git ignores raw datasets (`datasets/raw/*`), processed splits (`datasets/processed/*`), and large `.joblib` / `.npy` / `.pt` model binaries (`.gitignore`). On a fresh clone:

```powershell
git clone https://github.com/Charanroyal418/ShiftGuard.git
cd ShiftGuard

# 1. Configure environment variables
Copy-Item .env.example .env

# 2. Install backend + ML dependencies
pip install -r backend\requirements.txt
# Optional for CatBoost/LightGBM/Optuna/PyTorch waveform optimization:
pip install -r requirements-ml-opt.txt

# 3. Acquire open-access datasets & run Phase 2/3 preprocessing
python scripts\download_datasets.py
python scripts\validate_datasets.py
python scripts\prepare_datasets.py
python scripts\run_phase3_preprocessing.py

# 4. Build ML models, Phase 5 reliability, Phase 6 XAI & Phase 7 RAG (~3-5 min quick mode)
python scripts\run_phase4_pipeline.py --mode quick
python scripts\run_phase5_pipeline.py --mode quick
python scripts\run_phase6_pipeline.py --mode quick
python scripts\run_phase7_pipeline.py --mode quick

# 5. Optional: Download & audit AMI vs. Panic open datasets into data/ami_vs_panic/
python scripts\run_ami_panic_pipeline.py
# (If you hold PhysioNet credentialed approval for MIMIC-IV-ED v2.2, place CSV.GZ files in data/ami_vs_panic/raw/mimic_iv_ed/ first, then re-run.)

# 6. Optional: Download 100Hz PTB-XL waveforms (~1.65 GB) and train SE-ResNet1D fusion (needs >= 2 GB free RAM)
python scripts\run_ptbxl_waveforms_only.py
```

### Start Local Servers
```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Frontend (http://127.0.0.1:5173)
Push-Location frontend
npm install
npm run dev
Pop-Location
```

---

## 2. Containerized Deployment (Docker Compose)

Files included:
- `Dockerfile.backend`: Python 3.11-slim image installing `backend/requirements.txt`, exposing port `8000`, with `/api/v1/health` `HEALTHCHECK`.
- `Dockerfile.frontend`: Multi-stage Node 20 build (`npm ci && npm run build`) served by Nginx (`frontend/nginx.conf`) proxying `/api/` and `/health` to `http://backend:8000`.
- `docker-compose.yml`: Mounts persistent `./datasets`, `./saved_models`, and `./reports` volumes so artifacts generated on the host load cleanly without rebuilding images.

```powershell
# Prerequisite: datasets/, saved_models/, and reports/ must already be populated locally on host
docker compose up --build -d
# Access UI at http://localhost:8080 and API health at http://localhost:8000/api/v1/health
```

---

## 3. Split Cloud Deployment (Backend Container + Static Frontend)

1. **Backend (Render / Railway / Fly.io):**
   - Build from `Dockerfile.backend`, mount persistent storage at `/app/datasets` and `/app/saved_models`, set `APP_ENV=production`, `CORS_ORIGINS=https://<your-frontend-domain>`, and `DATABASE_URL` (PostgreSQL or persistent volume SQLite).
2. **Frontend (Vercel / Static CDN):**
   - Root directory: `frontend/`, build command: `npm run build`, output directory: `dist/`.
   - Uses `frontend/vercel.json` SPA fallback rewrites (`/(.*) -> /index.html`).
   - Set environment variable `VITE_API_BASE_URL=https://<your-backend-domain>` during frontend build.
