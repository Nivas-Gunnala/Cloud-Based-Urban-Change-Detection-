# Phase 5: React dashboard

The Vite + React dashboard provides a responsive image upload, client-side
validation, backend status, prediction summary, and side-by-side original,
Grad-CAM, and overlay results. The API base is configurable through
`VITE_API_BASE_URL`. For local development it is empty and Vite proxies `/api`
and `/health` to Flask at `127.0.0.1:5000`, avoiding a local CORS setup.

## Run locally

In one terminal, start the backend from the project root:

```powershell
python -m backend.app
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite. To point the interface at another backend,
copy `.env.example` to `.env.local`, set `VITE_API_BASE_URL` to that backend's
origin, and restart Vite. Do not include credentials in frontend environment
variables; values prefixed with `VITE_` are public in the built files.

## Use

Choose or drop a PNG, JPG/JPEG, or WEBP building crop (maximum 10 MB), then run
the damage analysis. The browser previews the image and renders the predicted
class, confidence, heatmap, and overlay. Unsupported image formats and oversize
files are rejected before upload. The backend applies its own independent file
and pixel limits.

## Validation performed

- `npm run build` succeeded with React and Vite.
- The Vite `/api/status` proxy returned the live Flask response with the model
  loaded on CPU.
- A held-out xBD crop submitted through the Vite proxy returned a prediction,
  confidence, and all three generated image URLs.
- The installed Edge session could not reach its localhost URL. The container
  served the dashboard page and its API via HTTP checks, but direct visual
  interaction in that browser session could not be confirmed.
