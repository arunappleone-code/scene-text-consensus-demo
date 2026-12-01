# SceneText Consensus web app

The app is in `frontend/`. It sends one uploaded image to the existing FastAPI worker. The worker runs YOLOv8m, YOLOv9c, YOLOv10n and YOLO11n, rasterises their boxes at confidence 0.25, creates the 0--4 vote map and C1--C4, then runs the selected OCR engine on the consensus crops.

## Run locally only

Run `Start_Localhost.ps1`. Open `http://127.0.0.1:8080`. This is a localhost-only deployment; it is not reachable from another device or from the Internet.

The current short-demo page does not ask for a bearer token. Results are retained in `runtime/jobs/` and can be downloaded as a ZIP. No ground-truth scoring is claimed for an uploaded image. Add authentication before using a public URL for anything other than a controlled demonstration.

## Public deployment

Public hosting is intentionally not configured for this project. The app is intended to run locally on the research PC.

Static hosting alone cannot run the bundled YOLO and OCR models.
