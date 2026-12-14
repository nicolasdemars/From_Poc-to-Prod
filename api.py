"""API FastAPI de prédiction des tags Stack Overflow."""

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model_service import get_predictor

app = FastAPI(title="Stack Overflow Tag Predictor", version="1.0.0")


class PredictionRequest(BaseModel):
    title: str = Field(min_length=1, examples=["How to parse JSON with Python?"])
    model: Literal["ml", "bert"] = "bert"
    threshold: float | None = Field(default=None, ge=0, le=1)


class BatchPredictionRequest(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=128)
    model: Literal["ml", "bert"] = "bert"
    threshold: float | None = Field(default=None, ge=0, le=1)


class PredictionResponse(BaseModel):
    predictions: list[list[str]]
    model: str


def run_prediction(titles: list[str], model: str, threshold: float | None) -> PredictionResponse:
    try:
        tags = get_predictor().predict(titles, model_name=model, threshold=threshold)
        return PredictionResponse(predictions=tags, model=model)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Prédit les tags pour une question unique."""
    return run_prediction([request.title], request.model, request.threshold)


@app.post("/predict/batch", response_model=PredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> PredictionResponse:
    """Prédit les tags pour une liste de questions."""
    return run_prediction(request.titles, request.model, request.threshold)
