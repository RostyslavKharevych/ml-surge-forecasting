# SurgeEgress Frontend Dashboard

Next.js App Router dashboard for the FastAPI service in `src/api.py`. It includes:

- Event explorer for 2025 held-out events, filtered by venue, type, and date.
- Observed-event curve showing baseline, actual demand, LightGBM predicted demand, and surge.
- Scenario Lab using `/simulate/options` and `/simulate`, with optional values left blank to use API defaults.
- A same-origin Next.js API proxy so the browser does not need cross-origin access to FastAPI.

## Local development

From the `frontend/` directory:

```bash
npm install
cp .env.example .env.local
npm run dev
```

In another terminal from the repository root, start the API:

```bash
uvicorn src.api:app --reload
```

Open `http://localhost:3000`.

## Vercel

Import the repository into Vercel and set **Root Directory** to `frontend`. Add the server-side environment variable `SURGE_API_URL` pointing to the deployed FastAPI service. The Next.js `/api/*` route proxies the supported API paths to that service.
