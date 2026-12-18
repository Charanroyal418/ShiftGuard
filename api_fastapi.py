"""Optional FastAPI adapter exposing the exact same REST API as ui_server.py.

Run with:
    uvicorn api_fastapi:app --host 127.0.0.1 --port 8000 --reload
"""

import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ui_backend import ShiftGuardBackend, assess_acute_symptoms

ROOT = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(ROOT, "ui")
BACKEND = ShiftGuardBackend()

app = FastAPI(title="ShiftGuard Research Platform API", version="1.2.0")


@app.get("/api/bootstrap")
def bootstrap():
    return BACKEND.get_bootstrap_payload()


@app.post("/api/predict")
async def predict(request: Request):
    try:
        return BACKEND.predict(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/robustness/start")
async def start_robustness(request: Request):
    try:
        return BACKEND.start_robustness_job(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/robustness/jobs")
def robustness_jobs():
    return {"jobs": BACKEND.get_robustness_jobs()}


@app.post("/api/uncertainty/evaluate")
async def evaluate_uncertainty(request: Request):
    try:
        return BACKEND.evaluate_uncertainty(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/datasets/inspect")
def inspect_dataset(key: str = "uci_all"):
    try:
        return BACKEND.inspect_dataset(key)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/datasets/upload")
async def upload_dataset(request: Request):
    try:
        return BACKEND.upload_dataset(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/models/train")
async def train_model(request: Request):
    try:
        return BACKEND.train_model_action(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/models/tune")
async def tune_model(request: Request):
    try:
        return BACKEND.tune_model_action(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/cardiac/acute-assess")
async def acute_assess(request: Request):
    try:
        res = assess_acute_symptoms(await request.json())
        BACKEND._log_activity("safety", f"Acute symptom safety check: {res['triage_level']}.")
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/history/clear")
def clear_history():
    BACKEND.storage.clear_history()
    BACKEND.prediction_history = []
    BACKEND.robustness_jobs = {}
    BACKEND.robustness_order = []
    BACKEND._log_activity("system", "Cleared persisted prediction and experiment history.")
    return {"ok": True}


@app.post("/api/rag")
async def rag_chat(request: Request):
    try:
        return BACKEND.rag_chat(await request.json())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/doc/{name}")
def read_doc(name: str):
    fname = os.path.basename(name)
    if fname not in BACKEND.docs:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"name": fname, "text": BACKEND.docs[fname]}


@app.post("/api/settings")
async def update_settings(request: Request):
    payload = await request.json()
    for k in ("active_model", "active_dataset", "train_scope", "rag_backend"):
        if k in payload:
            BACKEND.settings[k] = None if payload[k] in (None, "") else str(payload[k])
    if "threshold" in payload:
        BACKEND.settings["threshold"] = float(payload["threshold"])
    if "rag_top_k" in payload:
        BACKEND.settings["rag_top_k"] = int(payload["rag_top_k"])
    BACKEND.storage.save_settings(BACKEND.settings)
    return JSONResponse({"settings": BACKEND.settings})


@app.get("/")
def index():
    return FileResponse(os.path.join(UI_DIR, "index.html"))


app.mount("/", StaticFiles(directory=UI_DIR), name="ui")
