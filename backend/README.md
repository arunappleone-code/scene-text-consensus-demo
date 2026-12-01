# Backend

`main.py` exposes the FastAPI service and owns a bounded single-GPU queue. `worker.py` runs detection first and recognition second, saving artifacts under `runtime/jobs/<job-id>/`.

The service is sequential by design: models are loaded and released in a controlled order to avoid exhausting VRAM. The current public-demo mode does not require an access token; add authentication or an access gateway before sharing the URL beyond a short demonstration.

See `../docs/API.md` for routes and request formats.
