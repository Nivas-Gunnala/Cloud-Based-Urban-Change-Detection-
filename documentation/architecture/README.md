# Architecture notes

## Current local architecture

The React dashboard sends one building crop to the Flask API. The API loads the
existing five-layer CNN checkpoint once, returns a four-class prediction, and
generates Grad-CAM heatmap and overlay images. The current application
classifies building crops; it does not yet compare a pre/post image pair.

## Planned Docker Compose topology

- `frontend`: React static build served by unprivileged Nginx on container port
  8080; Nginx forwards `/api/*` and `/health` requests to the API service.
- `backend`: Flask/Gunicorn API, one CPU worker, and only the selected
  `best_xbd_aid_5layer.pth` checkpoint. It is reachable only on the private
  Compose network.
- `results_data`: named Docker volume for generated originals, heatmaps, and
  overlays.
- The xBD datasets, notebook files, and unused checkpoints are excluded from
  the build context.

## Cloud architecture

The supplied architecture diagram is a reference for a later phase. No AWS
resources, buckets, ECR repositories, IAM roles, or EKS clusters have been
created. AWS resource creation requires cost review before execution.
