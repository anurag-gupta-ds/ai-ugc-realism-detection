"""
main.py
FastAPI backend for the realism scoring product (pilot-100 model).

Run with:
    uvicorn main:app --reload
"""

import os
import shutil
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from model_utils import predict_realism

app = FastAPI(title="Realism Scoring API - Pilot v0.1")

# Allow the frontend (served separately) to call this API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this to your actual frontend URL once deployed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi"}
MAX_FILE_SIZE_MB = 100


@app.get("/")
def root():
    return {"status": "ok", "message": "Realism Scoring API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # --- basic validation ---
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    # --- save uploaded file to a temp location ---
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        size_mb = os.path.getsize(temp_path) / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            raise HTTPException(status_code=400, detail=f"File too large ({size_mb:.1f} MB). Max is {MAX_FILE_SIZE_MB} MB.")

        result = predict_realism(temp_path, video_name=file.filename)

        if "error" in result:
            raise HTTPException(status_code=422, detail=result["error"])

        return JSONResponse(content=result)

    finally:
        # always clean up the temp file, even if something failed
        if os.path.exists(temp_path):
            os.remove(temp_path)