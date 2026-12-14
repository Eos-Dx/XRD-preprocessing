"""Local, research-only adapter for both pinned FB27 models; no training."""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from xrd_preprocessing.fb27_models import FrozenFB27, score_reviewed_h5

RUNTIME = Path(os.environ.get("FB27_RUNTIME", "/runtime"))
MAX_UPLOAD = 512 * 1024**2
ROUTES = ("SD7DB", "W5N")


@asynccontextmanager
async def lifespan(app):
    # Fail before serving if either estimator or the NORMAL reference is missing.
    for route in ROUTES:
        FrozenFB27(RUNTIME, route=route)
    yield


app = FastAPI(title="Aramina FB27 research API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ready", "models": ROUTES, "research_only": True}


@app.post("/predict")
def predict(
    input_h5: Annotated[UploadFile, File()],
    request_json: Annotated[str, Form()],
):
    """Submit one reviewed v0.3 H5 and a patient_id, biopsy_side, scan_ids manifest."""
    if Path(input_h5.filename or "").suffix.lower() != ".h5":
        raise HTTPException(400, "input_h5 must be an .h5 file")
    if input_h5.size is not None and input_h5.size > MAX_UPLOAD:
        raise HTTPException(413, "H5 exceeds the research upload limit")
    if len(request_json) > 10_000:
        raise HTTPException(413, "Reviewed exam manifest is too large")
    try:
        exam = json.loads(request_json)
        if not isinstance(exam, dict) or set(exam) != {
            "patient_id",
            "biopsy_side",
            "scan_ids",
        }:
            raise ValueError("Invalid reviewed exam manifest")
        with TemporaryDirectory(prefix="fb27-") as temp:
            path = Path(temp) / "exam.h5"
            with path.open("wb") as stream:
                size = 0
                while block := input_h5.file.read(1024**2):
                    size += len(block)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "H5 exceeds the research upload limit")
                    stream.write(block)
            return score_reviewed_h5(path, runtime=RUNTIME, **exam)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            422, "H5 or reviewed exam does not match the FB27 contract"
        ) from exc
