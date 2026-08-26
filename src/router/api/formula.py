"""HTTP endpoint for the minimal formula-document pipeline."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.pipeline import PipelineDependencyError, get_pipeline

router = APIRouter(prefix="/api/formula", tags=["Formula OCR"])

BASE_DIR = Path(__file__).resolve().parents[3]
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@router.post("/")
async def formula_ocr(file: UploadFile = File(...)):
    """Run layout + text detection + formula OCR for one document image."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type {suffix or '<none>'}; use {sorted(ALLOWED_SUFFIXES)}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_hash = hashlib.sha256(content).hexdigest()
    image_path = UPLOAD_DIR / f"{file_hash}{suffix}"
    if not image_path.exists():
        image_path.write_bytes(content)

    try:
        result = await asyncio.to_thread(get_pipeline().predict, str(image_path))
    except PipelineDependencyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline inference failed: {exc}") from exc

    result["filename"] = file.filename
    result["file_hash"] = file_hash
    return result


@router.get("/health")
async def formula_health():
    """Report configured model names without initializing large model weights."""
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "layout_model": pipeline.layout_model_name,
        "text_detection_model": pipeline.text_detection_model_name,
        "formula_model": pipeline.formula_model_name,
        "engine": pipeline.engine,
        "formula_engine": pipeline.formula_engine,
    }
