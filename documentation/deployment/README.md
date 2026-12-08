# Deployment notes

## Local application

Backend and frontend development instructions are in their phase READMEs.

## Docker Compose

The Compose configuration is in `docker-compose.yml`. Once the Docker Engine
is running:

```powershell
docker compose up --build
```

Open `http://localhost:8081` (the port is restricted to localhost by default).
If that port is occupied, set `FRONTEND_PORT` in `.env` to an available port.
Stop the stack with `Ctrl+C`, then run
`docker compose down`. The named `results_data` volume persists generated
images. Remove it only if you want to discard those results:

```powershell
docker compose down --volumes
```

Container builds exclude datasets and all checkpoints except the selected CNN
weights. This Compose deployment publishes only the frontend port; Flask stays
private to the Compose network.

Validation on 23 November 2026:

- Both images built successfully. The backend uses the CPU-only PyTorch wheel;
  the frontend uses an unprivileged Nginx image.
- Both containers started; the backend health check passed.
- The frontend page and `/api/status` returned HTTP 200 through the local-only
  frontend port.
- A held-out crop returned `major-damage` with 0.8208 confidence. Original,
  heatmap, and overlay URLs each returned HTTP 200 with image bytes.
- The chosen port is `127.0.0.1:8081` because port 8080 was occupied.
- `docker compose down` stops the services while retaining `icc_results_data`.
