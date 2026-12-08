#!/bin/bash
set -euo pipefail
exec > >(tee /var/log/xbd-bootstrap.log | logger -t xbd-bootstrap -s 2>/dev/console) 2>&1

REGION="us-east-1"
REGISTRY="003863126465.dkr.ecr.us-east-1.amazonaws.com"
BACKEND_IMAGE="${REGISTRY}/xbd-monitoring-backend:latest"
FRONTEND_IMAGE="${REGISTRY}/xbd-monitoring-frontend:latest"
RESULTS_BUCKET="xbd-monitoring-003863126465-us-east-1-data"

dnf install -y docker
systemctl enable --now docker

aws ecr get-login-password --region "$REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY"
docker pull "$BACKEND_IMAGE"
docker pull "$FRONTEND_IMAGE"

docker network create xbd-app || true
docker volume create xbd-results
docker rm -f xbd-frontend xbd-backend || true

docker run --detach \
  --name xbd-backend \
  --restart unless-stopped \
  --network xbd-app \
  --network-alias backend \
  --volume xbd-results:/var/lib/xbd-results \
  --env MODEL_CHECKPOINT=/app/best_xbd_aid_5layer.pth \
  --env SEGMENTATION_CHECKPOINT=/app/best_siamese_damage_segmentation_candidate.pth \
  --env MODEL_DEVICE=cpu \
  --env RESULTS_DIR=/var/lib/xbd-results \
  --env AWS_REGION="$REGION" \
  --env S3_BUCKET_NAME="$RESULTS_BUCKET" \
  "$BACKEND_IMAGE"

docker run --detach \
  --name xbd-frontend \
  --restart unless-stopped \
  --network xbd-app \
  --publish 80:8080 \
  "$FRONTEND_IMAGE"

echo "xBD frontend and backend containers started"
