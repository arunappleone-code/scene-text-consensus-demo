# SceneText Consensus frontend

This is a static, mobile-friendly browser interface for the FastAPI backend in `../backend`. It uploads one image, polls the persistent job, displays the agreement colour map, C1–C4 outputs, recognition text and a results ZIP.

## Run locally

1. Run `Start_Localhost.ps1` from the bundle root. It starts the API and browser server on the same PC.
2. Open `http://127.0.0.1:8080`.
3. Alternatively, start the backend with `Start_On_Source_PC.ps1` and, from this folder, run `py -m http.server 8080 --bind 127.0.0.1`.
4. The current short-demo configuration does not ask for an access token. Add authentication before exposing the app to an untrusted audience.

For a public URL, expose the unified FastAPI process through HTTPS (for example, ngrok). Static hosting alone cannot execute the YOLO/OCR models.
