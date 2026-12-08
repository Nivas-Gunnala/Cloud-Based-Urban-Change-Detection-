"""Flask application factory and local development entry point."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from flask import Flask, jsonify

from backend.routes.api import api
from backend.services.inference import InferenceService
from backend.services.object_storage import ResultObjectStore
from backend.services.segmentation import DamageSegmentationService


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_app(config: dict | None = None, *, model=None, explainer=None,
               segmentation_model=None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=22 * 1024 * 1024,
        MAX_IMAGE_UPLOAD_BYTES=10 * 1024 * 1024,
        MAX_IMAGE_PIXELS=40_000_000,
        RESULTS_DIR=Path(os.environ.get("RESULTS_DIR", PROJECT_ROOT / "backend" / "results")),
        MODEL_CHECKPOINT=Path(os.environ.get("MODEL_CHECKPOINT", PROJECT_ROOT / "best_xbd_aid_5layer.pth")),
        MODEL_DEVICE=os.environ.get("MODEL_DEVICE", "auto"),
        SEGMENTATION_CHECKPOINT=Path(os.environ.get(
            "SEGMENTATION_CHECKPOINT",
            PROJECT_ROOT / "training" / "artifacts" / "siamese_segmentation_full_candidate" /
            "best_siamese_damage_segmentation_candidate.pth",
        )),
        S3_BUCKET_NAME=os.environ.get("S3_BUCKET_NAME", ""),
        AWS_REGION=os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "")),
    )
    if config:
        app.config.update(config)
    kwargs = {"device_name": app.config["MODEL_DEVICE"], "model": model}
    if explainer is not None:
        kwargs["explainer"] = explainer
    service = InferenceService(app.config["MODEL_CHECKPOINT"], **kwargs)
    app.extensions["inference_service"] = service
    segmentation_service = DamageSegmentationService(
        app.config["SEGMENTATION_CHECKPOINT"],
        device_name=app.config["MODEL_DEVICE"],
        model=segmentation_model,
    )
    app.extensions["segmentation_service"] = segmentation_service
    app.extensions["result_object_store"] = ResultObjectStore(
        app.config["S3_BUCKET_NAME"],
        app.config["AWS_REGION"],
        client=app.config.get("S3_CLIENT"),
    )
    app.register_blueprint(api)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(success=False, error="Request exceeds the 20 MB total upload limit (10 MB per image)."), 413

    logging.basicConfig(level=logging.INFO)
    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
