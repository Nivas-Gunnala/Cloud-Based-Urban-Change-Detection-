"""API tests with lightweight mock inference; no checkpoint is needed."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from backend.app import create_app
from explainability.gradcam import Explanation


class FakeModel(torch.nn.Module):
    def forward(self, tensor):
        return torch.tensor([[0.1, 0.2, 2.0, 0.3]], device=tensor.device)


class FakeSegmentationModel(torch.nn.Module):
    def forward(self, before, after):
        logits = torch.zeros((before.shape[0], 5, 192, 192), device=before.device)
        logits[:, 4] = 2.0
        return logits


class FakeS3Client:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, **_kwargs):
        self.objects[(Bucket, Key)] = Body.read()

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


def fake_explainer(_model, image, _device):
    heat = Image.new("RGB", image.size, (255, 0, 0))
    return Explanation(2, "major-damage", 0.72, heat, Image.blend(image, heat, 0.4),
                       torch.ones((160, 160), dtype=torch.float32).numpy())


def png_bytes() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (64, 64), (80, 120, 160)).save(stream, format="PNG")
    return stream.getvalue()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(
            {"TESTING": True, "RESULTS_DIR": Path(self.temp.name), "MAX_IMAGE_PIXELS": 100_000},
            model=FakeModel(), explainer=fake_explainer,
            segmentation_model=FakeSegmentationModel(),
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp.cleanup()

    def upload(self, name="satellite.png", payload=None):
        return {"image": (io.BytesIO(payload if payload is not None else png_bytes()), name)}

    def test_health_and_model_status(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        response = self.client.get("/api/status")
        self.assertTrue(response.json["model_loaded"])
        self.assertFalse(response.json["object_storage_enabled"])
        self.assertEqual(response.json["device"], "cpu")

    def test_s3_results_are_saved_and_served_after_local_copy_is_missing(self):
        fake_s3 = FakeS3Client()
        app = create_app(
            {"TESTING": True, "RESULTS_DIR": Path(self.temp.name), "MAX_IMAGE_PIXELS": 100_000,
             "S3_BUCKET_NAME": "private-test-bucket", "S3_CLIENT": fake_s3},
            model=FakeModel(), explainer=fake_explainer,
            segmentation_model=FakeSegmentationModel(),
        )
        client = app.test_client()
        response = client.post("/api/explain", data=self.upload(), content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(client.get("/api/status").json["object_storage_enabled"])
        image_id = response.json["image_id"]
        for filename in ("original.png", "heatmap.png", "overlay.png"):
            (Path(self.temp.name) / image_id / filename).unlink()
        result_response = client.get(response.json["overlay_url"])
        self.assertEqual(result_response.status_code, 200)
        self.assertTrue(result_response.data)

    def test_prediction_response(self):
        response = self.client.post("/api/predict", data=self.upload(), content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["predicted_class"], "major-damage")
        self.assertGreater(response.json["confidence"], 0)

    def test_explanation_response_and_image_urls(self):
        response = self.client.post("/api/explain", data=self.upload(), content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        self.assertIn("image_id", response.json)
        for key in ("original_url", "heatmap_url", "overlay_url"):
            image_response = self.client.get(response.json[key])
            self.assertEqual(image_response.status_code, 200)
            self.assertTrue(image_response.data)
            image_response.close()

    def test_missing_upload(self):
        self.assertEqual(self.client.post("/api/predict").status_code, 400)

    def test_empty_upload(self):
        self.assertEqual(self.client.post("/api/predict", data={"image": (io.BytesIO(b""), "empty.png")}, content_type="multipart/form-data").status_code, 400)

    def test_unsupported_file_type(self):
        self.assertEqual(self.client.post("/api/predict", data=self.upload("payload.exe"), content_type="multipart/form-data").status_code, 400)

    def test_invalid_image_content(self):
        self.assertEqual(self.client.post("/api/predict", data=self.upload(payload=b"not an image"), content_type="multipart/form-data").status_code, 400)

    def test_upload_size_limit(self):
        response = self.client.post("/api/predict", data=self.upload(payload=b"x" * (10 * 1024 * 1024 + 10)), content_type="multipart/form-data")
        self.assertEqual(response.status_code, 413)
        self.assertFalse(response.json["success"])

    def test_image_pixel_limit(self):
        stream = io.BytesIO()
        Image.new("RGB", (400, 300)).save(stream, format="PNG")
        response = self.client.post("/api/predict", data=self.upload(payload=stream.getvalue()), content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertIn("40 megapixel", response.json["error"])

    def test_unknown_result_is_not_found(self):
        self.assertEqual(self.client.get("/api/results/../original.png").status_code, 404)

    def test_paired_image_segmentation_and_result_urls(self):
        response = self.client.post("/api/segment", data={
            "pre_image": (io.BytesIO(png_bytes()), "before.png"),
            "post_image": (io.BytesIO(png_bytes()), "after.png"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["experimental"])
        self.assertEqual(response.json["class_percentages_of_predicted_building_pixels"]["destroyed"], 100.0)
        for key in ("damage_map_url", "overlay_url"):
            image_response = self.client.get(response.json[key])
            self.assertEqual(image_response.status_code, 200)
            self.assertTrue(image_response.data)
            image_response.close()

    def test_paired_images_must_be_aligned(self):
        other = io.BytesIO()
        Image.new("RGB", (32, 32)).save(other, format="PNG")
        other.seek(0)
        response = self.client.post("/api/segment", data={
            "pre_image": (io.BytesIO(png_bytes()), "before.png"),
            "post_image": (other, "after.png"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertIn("spatially aligned", response.json["error"])


if __name__ == "__main__":
    unittest.main()
