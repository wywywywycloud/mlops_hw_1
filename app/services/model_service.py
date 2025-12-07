"""Service layer for training, storing and using ML models."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
from uuid import uuid4

import joblib
from sklearn.datasets import load_iris

from app.ml.registry import create_estimator, get_model_class, list_model_classes

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    """In memory representation of a trained model."""

    id: str
    model_class: str
    hyperparams: Dict[str, Any]
    status: str
    created_at: datetime
    updated_at: datetime
    path: Path
    estimator: Any = field(repr=False)


class ModelRegistry:
    """Registry that keeps track of trained models."""

    def __init__(self, storage_dir: Path) -> None:
        self._storage_dir = storage_dir
        self._models: Dict[str, TrainedModel] = {}

    def list_classes(self) -> List[Dict[str, Any]]:
        """Return metadata for available model classes."""
        result: List[Dict[str, Any]] = []
        for cls in list_model_classes():
            result.append(
                {
                    "key": cls.key,
                    "name": cls.name,
                    "description": cls.description,
                    "hyperparams": [
                        {
                            "name": hp.name,
                            "type": hp.type,
                            "default": hp.default,
                            "description": hp.description,
                        }
                        for hp in cls.hyperparams
                    ],
                }
            )
        return result

    def list_models(self) -> List[TrainedModel]:
        """Return list of trained models."""
        return list(self._models.values())

    def get_model(self, model_id: str) -> TrainedModel:
        """Return model by identifier or raise KeyError."""
        try:
            return self._models[model_id]
        except KeyError as exc:
            raise KeyError(f"Model with id '{model_id}' not found.") from exc

    def train_model(self, model_class: str, hyperparams: Dict[str, Any]) -> TrainedModel:
        """Train new model and store it in registry."""
        logger.info("Starting training for model_class=%s hyperparams=%s", model_class, hyperparams)
        _ = get_model_class(model_class)

        estimator = create_estimator(model_class, hyperparams)
        dataset = load_iris()
        X, y = dataset.data, dataset.target

        estimator.fit(X, y)

        model_id = str(uuid4())
        model_path = self._storage_dir / f"{model_id}.joblib"
        joblib.dump(estimator, model_path)

        now = datetime.utcnow()
        trained = TrainedModel(
            id=model_id,
            model_class=model_class,
            hyperparams=hyperparams,
            status="ready",
            created_at=now,
            updated_at=now,
            path=model_path,
            estimator=estimator,
        )
        self._models[model_id] = trained
        logger.info("Finished training model_id=%s", model_id)
        return trained

    def retrain_model(
        self,
        model_id: str,
        hyperparams: Dict[str, Any] | None = None,
    ) -> TrainedModel:
        """Retrain existing model with optional new hyperparameters."""
        existing = self.get_model(model_id)
        new_hyperparams = hyperparams or existing.hyperparams
        logger.info("Retraining model_id=%s with hyperparams=%s", model_id, new_hyperparams)

        estimator = create_estimator(existing.model_class, new_hyperparams)
        dataset = load_iris()
        X, y = dataset.data, dataset.target
        estimator.fit(X, y)

        joblib.dump(estimator, existing.path)
        existing.estimator = estimator
        existing.hyperparams = new_hyperparams
        existing.updated_at = datetime.utcnow()
        logger.info("Retrained model_id=%s", model_id)
        return existing

    def delete_model(self, model_id: str) -> None:
        """Delete model from registry and remove its file."""
        model = self.get_model(model_id)
        logger.info("Deleting model_id=%s", model_id)
        try:
            if model.path.exists():
                model.path.unlink()
        except OSError:
            logger.exception("Failed to delete model file for model_id=%s", model_id)
        self._models.pop(model_id, None)

    def predict(
        self,
        model_id: str,
        data: List[List[float]],
    ) -> Tuple[List[int], List[List[float]] | None]:
        """Run prediction for given model and data."""
        model = self.get_model(model_id)
        estimator = model.estimator
        if estimator is None:
            estimator = joblib.load(model.path)
            model.estimator = estimator

        import numpy as np

        X = np.asarray(data)
        preds = estimator.predict(X)
        preds_list = [int(x) for x in preds]

        proba_list: List[List[float]] | None = None
        if hasattr(estimator, "predict_proba"):
            proba = estimator.predict_proba(X)
            proba_list = proba.tolist()
        return preds_list, proba_list
