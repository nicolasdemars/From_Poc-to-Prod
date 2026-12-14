"""Chargement unique et inférence des modèles de classification de tags."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ML_PATH = MODELS_DIR / "ml_tfidf_logreg_DEMARS.joblib"
DL_DIR = MODELS_DIR / "dl_bert_finetuned_DEMARS"

ModelName = Literal["ml", "bert"]


class TagPredictor:
    """Expose les modèles ML et BERT avec une API d'inférence commune."""

    def __init__(self) -> None:
        self._ml_bundle = None
        self._tokenizer = None
        self._bert_model = None
        self._bert_mlb = None

    def _load_ml(self) -> None:
        if self._ml_bundle is None:
            if not ML_PATH.exists():
                raise FileNotFoundError(f"Modèle ML introuvable : {ML_PATH}")
            self._ml_bundle = joblib.load(ML_PATH)

    def _load_bert(self) -> None:
        if self._bert_model is None:
            if not DL_DIR.exists():
                raise FileNotFoundError(f"Checkpoint BERT introuvable : {DL_DIR}")
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(DL_DIR)
            self._bert_model = AutoModelForSequenceClassification.from_pretrained(DL_DIR)
            self._bert_model.eval()
            self._bert_mlb = joblib.load(DL_DIR / "mlb_DEMARS.joblib")

    def predict(
        self, titles: list[str], model_name: ModelName = "bert", threshold: float | None = None
    ) -> list[list[str]]:
        if not titles:
            return []
        if any(not title.strip() for title in titles):
            raise ValueError("Chaque titre doit contenir du texte.")

        if model_name == "ml":
            self._load_ml()
            assert self._ml_bundle is not None
            vectorizer = self._ml_bundle["vectorizer"]
            classifier = self._ml_bundle["classifier"]
            label_binarizer = self._ml_bundle["mlb"]
            decision_threshold = threshold if threshold is not None else self._ml_bundle["threshold"]
            probabilities = classifier.predict_proba(vectorizer.transform([title.lower() for title in titles]))
        else:
            self._load_bert()
            assert self._tokenizer is not None and self._bert_model is not None and self._bert_mlb is not None
            label_binarizer = self._bert_mlb
            decision_threshold = threshold if threshold is not None else 0.45
            import torch

            inputs = self._tokenizer(
                titles, padding=True, truncation=True, max_length=64, return_tensors="pt"
            )
            with torch.inference_mode():
                probabilities = torch.sigmoid(self._bert_model(**inputs).logits).cpu().numpy()

        predictions = (probabilities >= decision_threshold).astype(int)
        return [list(tags) for tags in label_binarizer.inverse_transform(predictions)]


@lru_cache
def get_predictor() -> TagPredictor:
    """Conserve les poids en mémoire entre les requêtes."""
    return TagPredictor()
