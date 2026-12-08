FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_CHECKPOINT=/app/best_xbd_aid_5layer.pth \
    SEGMENTATION_CHECKPOINT=/app/best_siamese_damage_segmentation_candidate.pth \
    MODEL_DEVICE=cpu \
    RESULTS_DIR=/var/lib/xbd-results

WORKDIR /app

# OpenCV's headless wheel and PyTorch need the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu \
       --extra-index-url https://pypi.org/simple "torch==2.13.0" \
    && python -m pip install -r /app/backend/requirements.txt

COPY backend /app/backend
COPY explainability /app/explainability
COPY segmentation /app/segmentation
COPY best_xbd_aid_5layer.pth /app/best_xbd_aid_5layer.pth
COPY training/artifacts/siamese_segmentation_full_candidate/best_siamese_damage_segmentation_candidate.pth /app/best_siamese_damage_segmentation_candidate.pth

RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home appuser \
    && mkdir -p /var/lib/xbd-results \
    && chown -R appuser:appuser /var/lib/xbd-results

USER appuser
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

CMD ["gunicorn", "--bind=0.0.0.0:5000", "--workers=1", "--threads=1", "--timeout=120", "backend.app:create_app()"]
