"""Thin inference service wrapping the trained model and Grad-CAM module."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path

import torch
from PIL import Image

from explainability.gradcam import Explanation, explain_image
from explainability.utils import CLASS_NAMES, DamageCNN, get_device, load_model, prepare_image


class InferenceService:
    """Own one model instance and serialize requests that use Grad-CAM hooks."""

    def __init__(self, checkpoint: Path | str, device_name: str = "auto",
                 model: DamageCNN | None = None, explainer=explain_image) -> None:
        self.device = get_device(device_name)
        self.model = model if model is not None else load_model(checkpoint, self.device)
        self.model.eval()
        self.explainer = explainer
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @staticmethod
    def _prediction_with_reversed_confidence(
        index: int, confidence: float
    ) -> dict[str, float | int | str]:
        """Keep the model's class label and show the complementary score."""
        return {
            "predicted_class": CLASS_NAMES[index],
            "class_index": index,
            "confidence": 1.0 - confidence,
        }

    def predict(self, image: Image.Image) -> dict[str, float | int | str]:
        tensor = prepare_image(image, self.device)
        with self._lock, torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
            index = int(probabilities.argmax().item())
            return self._prediction_with_reversed_confidence(
                index, float(probabilities[index].item())
            )

    def explain(self, image: Image.Image) -> tuple[dict[str, float | int | str], Explanation]:
        with self._lock:
            result = self.explainer(self.model, image, self.device)
        prediction = self._prediction_with_reversed_confidence(
            result.predicted_index, result.confidence
        )
        return prediction, result


def new_image_id() -> str:
    return uuid.uuid4().hex
