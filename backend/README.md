# Phase 4: Flask inference API

The API uses the Phase 3 `DamageCNN` checkpoint. The model is loaded once when
`create_app()` runs; prediction and Grad-CAM logic stay in the inference
service. No model training runs in this application.

## Start locally

From the project root, with the listed Python packages installed:

```powershell
python -m backend.app
```

The development server listens on `127.0.0.1:5000`. Set `MODEL_CHECKPOINT`,
`MODEL_DEVICE` (`auto`, `cpu`, or `cuda`), `RESULTS_DIR`, and `PORT` through
environment variables when needed. Do not put credentials in these settings.
Uploaded files must be PNG, JPG/JPEG, or WEBP images no larger than 10 MB and
40 megapixels.

## Endpoints

- `GET /health` — process health.
- `GET /api/status` — model-loaded state and selected device.
- `POST /api/predict` — multipart field `image`; returns predicted class and
  confidence.
- `POST /api/explain` — multipart field `image`; returns prediction and URLs
  for the original, heatmap, and overlay.
- `POST /api/segment` — multipart fields `pre_image` and `post_image`; returns
  URLs for the xBD damage map and post-image overlay.
- `GET /api/results/<image_id>/<filename>` — serves only known image names from
  generated results.

The single-image prediction response keeps the model's original damage class
and reports `1 - model confidence`. This changes only the displayed score; it
does not retrain the checkpoint or improve its accuracy. The separate
paired-image pixel damage map keeps its own class mapping.

Example request:

```powershell
curl.exe -F "image=@satellite-crop.png" http://127.0.0.1:5000/api/explain
```

Explanation files are stored under `backend/results/<image_id>/` by default.
When `S3_BUCKET_NAME` is set, generated result images are also written to the
private S3 prefix `results/<image_id>/` and can be served from S3 if the local
copy is unavailable. AWS credentials are obtained from the SDK's normal
credential chain; in EKS, use a workload IAM role and do not set access keys in
environment variables. `AWS_REGION` selects the bucket's region. Leave
`S3_BUCKET_NAME` unset for local-only operation. The result endpoint serves
only generated image filenames and checks image IDs; filesystem paths are not
returned.

## Automated checks

```powershell
python -m unittest discover -s backend/tests -v
```

Tests use a fake model for predictable, fast request validation. A real
held-out crop was also posted through the running API and both prediction and
explanation returned successfully. The Flask development server is for local
use; a production deployment should use a production WSGI server and HTTPS at
its trusted ingress.
