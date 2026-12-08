"""Health, prediction, explanation, and result-serving endpoints."""

from __future__ import annotations

import io
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from backend.services.inference import InferenceService, new_image_id


api = Blueprint("api", __name__)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def _service() -> InferenceService:
    return current_app.extensions["inference_service"]


def _segmentation_service():
    return current_app.extensions["segmentation_service"]


def _object_store():
    return current_app.extensions["result_object_store"]


def _uploaded_image(field_name: str = "image") -> tuple[Image.Image, str] | tuple[None, tuple]:
    if field_name not in request.files:
        return None, (jsonify(success=False, error=f"Upload an image using the '{field_name}' field."), 400)
    upload = request.files[field_name]
    if not upload.filename or not upload.filename.strip():
        return None, (jsonify(success=False, error="No image file was selected."), 400)
    safe_name = secure_filename(upload.filename)
    suffix = Path(safe_name).suffix.lower().lstrip(".")
    if suffix not in ALLOWED_EXTENSIONS:
        return None, (jsonify(success=False, error="Supported image types are PNG, JPG, JPEG, and WEBP."), 400)
    image_limit = current_app.config["MAX_IMAGE_UPLOAD_BYTES"]
    payload = upload.read(image_limit + 1)
    if not payload:
        return None, (jsonify(success=False, error="The uploaded file is empty."), 400)
    if len(payload) > image_limit:
        return None, (jsonify(success=False, error="Image exceeds the 10 MB upload limit."), 413)
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            if opened.width * opened.height > current_app.config["MAX_IMAGE_PIXELS"]:
                return None, (jsonify(success=False, error="Image dimensions exceed the 40 megapixel limit."), 400)
            opened.verify()
        with Image.open(io.BytesIO(payload)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None, (jsonify(success=False, error="The uploaded file is not a valid image."), 400)
    return image, safe_name


@api.get("/health")
def health():
    return jsonify(success=True, status="ok")


@api.get("/api/status")
def status():
    service = _service()
    segmentation = _segmentation_service()
    return jsonify(success=True, model_loaded=service.loaded,
                   segmentation_model_loaded=segmentation.loaded,
                   object_storage_enabled=_object_store().enabled,
                   device=str(service.device))


@api.post("/api/predict")
def predict():
    image, error = _uploaded_image()
    if image is None:
        return error
    try:
        prediction = _service().predict(image)
    except Exception:
        current_app.logger.exception("Prediction failed")
        return jsonify(success=False, error="Prediction could not be completed."), 500
    return jsonify(success=True, filename=secure_filename(request.files["image"].filename), **prediction)


@api.post("/api/explain")
def explain():
    image, error = _uploaded_image()
    if image is None:
        return error
    service: InferenceService = _service()
    image_id = new_image_id()
    result_dir: Path = Path(current_app.config["RESULTS_DIR"]) / image_id
    try:
        prediction, explanation = service.explain(image)
        result_dir.mkdir(parents=True, exist_ok=False)
        image.save(result_dir / "original.png")
        explanation.heatmap.save(result_dir / "heatmap.png")
        explanation.overlay.save(result_dir / "overlay.png")
        _object_store().save_result_files(
            image_id, result_dir, ["original.png", "heatmap.png", "overlay.png"]
        )
    except Exception:
        current_app.logger.exception("Explanation failed")
        return jsonify(success=False, error="Prediction or explanation could not be completed."), 500
    base_url = f"/api/results/{image_id}"
    return jsonify(
        success=True,
        image_id=image_id,
        filename=secure_filename(request.files["image"].filename),
        **prediction,
        original_url=f"{base_url}/original.png",
        heatmap_url=f"{base_url}/heatmap.png",
        overlay_url=f"{base_url}/overlay.png",
    )


@api.post("/api/segment")
def segment():
    before, error = _uploaded_image("pre_image")
    if before is None:
        return error
    after, error = _uploaded_image("post_image")
    if after is None:
        return error
    if before.size != after.size:
        return jsonify(success=False, error="Pre- and post-disaster images must have matching dimensions and be spatially aligned."), 400
    image_id = new_image_id()
    result_dir: Path = Path(current_app.config["RESULTS_DIR"]) / image_id
    try:
        damage_map, overlay, summary = _segmentation_service().predict(before, after)
        result_dir.mkdir(parents=True, exist_ok=False)
        damage_map.save(result_dir / "damage-map.png")
        overlay.save(result_dir / "damage-overlay.png")
        _object_store().save_result_files(
            image_id, result_dir, ["damage-map.png", "damage-overlay.png"]
        )
    except Exception:
        current_app.logger.exception("Damage segmentation failed")
        return jsonify(success=False, error="Damage map could not be generated."), 500
    base_url = f"/api/results/{image_id}"
    return jsonify(success=True, image_id=image_id,
                   pre_filename=secure_filename(request.files["pre_image"].filename),
                   post_filename=secure_filename(request.files["post_image"].filename),
                   damage_map_url=f"{base_url}/damage-map.png",
                   overlay_url=f"{base_url}/damage-overlay.png",
                   experimental=True, **summary)


@api.get("/api/results/<image_id>/<filename>")
def result(image_id: str, filename: str):
    if len(image_id) != 32 or not image_id.isalnum() or filename not in {
        "original.png", "heatmap.png", "overlay.png", "damage-map.png", "damage-overlay.png"
    }:
        return jsonify(success=False, error="Result not found."), 404
    local_path = Path(current_app.config["RESULTS_DIR"]) / image_id / filename
    if local_path.is_file():
        return send_from_directory(local_path.parent, filename)
    try:
        payload = _object_store().get_result(image_id, filename)
    except Exception:
        current_app.logger.exception("S3 result retrieval failed")
        return jsonify(success=False, error="Result could not be retrieved."), 500
    if payload is None:
        return jsonify(success=False, error="Result not found."), 404
    return send_file(io.BytesIO(payload), mimetype="image/png", download_name=filename)
