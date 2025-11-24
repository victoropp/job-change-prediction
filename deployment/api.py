"""FastAPI service for job change prediction."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI
from fastapi import FastAPI
from pydantic import BaseModel
import json
from src import config

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.predict import load_pipeline, predict_from_dataframe  # noqa: E402


class JobRecord(BaseModel):
    enrollee_id: Optional[int] = None
    city: Optional[str] = None
    city_development_index: Optional[float] = None
    gender: Optional[str] = None
    relevent_experience: Optional[str] = None
    enrolled_university: Optional[str] = None
    education_level: Optional[str] = None
    major_discipline: Optional[str] = None
    experience: Optional[str] = None
    company_size: Optional[str] = None
    company_type: Optional[str] = None
    last_new_job: Optional[str] = None
    training_hours: Optional[float] = None


app = FastAPI(title="Job Change Prediction API", version="0.1.0")
_pipeline = None
_threshold = 0.5
_threshold_info = {}


@app.on_event("startup")
def _load_model() -> None:
    global _pipeline, _threshold, _threshold_info
    _pipeline = load_pipeline()
    
    # Load optimal threshold
    try:
        threshold_path = config.MODELS_DIR / "optimal_threshold.json"
        if threshold_path.exists():
            with open(threshold_path, "r") as f:
                _threshold_info = json.load(f)
                _threshold = _threshold_info.get("threshold", 0.5)
                print(f"Loaded optimal threshold: {_threshold}")
    except Exception as e:
        print(f"Error loading threshold: {e}")
        _threshold = 0.5


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok", 
        "model_loaded": _pipeline is not None,
        "threshold": _threshold
    }


@app.get("/threshold")
def get_threshold() -> dict:
    return {
        "threshold": _threshold,
        "info": _threshold_info
    }


@app.post("/predict")
def predict(records: List[JobRecord]) -> List[dict]:
    if _pipeline is None:
        raise RuntimeError("Model not loaded")
    frame = pd.DataFrame([record.dict() for record in records])
    preds = predict_from_dataframe(frame, _pipeline, threshold=_threshold)
    if "enrollee_id" in frame.columns:
        preds.insert(0, "enrollee_id", frame["enrollee_id"])
    return preds.to_dict(orient="records")
