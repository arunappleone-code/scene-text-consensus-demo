# SceneText Consensus Demo

This repository contains the FastAPI backend and browser frontend for the multilingual scene-text demo from the research project.

The application accepts one image and runs YOLOv8m, YOLOv9c, YOLOv10n and YOLO11n. Each detector becomes a binary pixel mask; the masks are summed to votes from 0 to 4. C1, C2, C3 and C4 retain pixels receiving at least 1, 2, 3 and 4 votes. The interface displays detector boxes, masks, colour agreement maps, consensus masks and OCR output.

## Model files are intentionally excluded from Git

The trained checkpoints and foundation-model files are several gigabytes and are excluded by `.gitignore`. Keep them in the private research bundle or a private model release. A code-only clone cannot run GPU inference until these directories are restored:

```text
models/yolo/models/
models/ocr/ocr_base/
models/ocr/ocr_finetuned/
models/ocr/paddle_assets/
```

Do not commit datasets, runtime jobs, credentials or `.env` files.

## Windows quick start

1. Install Python 3.12, Git and a CUDA-compatible PyTorch environment. Read `docs/SETUP_WINDOWS.md` first.
2. Clone the repository and restore the ignored model directories from the private research bundle, preserving their paths.
3. If paths differ, copy `config/backend.json` to `config/backend.local.json` and edit it.
4. Start the unified local app:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\Start_On_Source_PC.ps1 -Port 8000
   ```

5. Open `http://127.0.0.1:8000`, upload an image, choose the OCR engine and choose pretrained or fine-tuned weights.

`Start_Localhost.ps1` remains available for the older two-port layout. The unified API serves the frontend and `/api` routes from one origin, which is convenient for tunnels.

## Optional ngrok demo

With the local app running:

```powershell
ngrok http 8000
```

For an assigned domain:

```powershell
ngrok http --domain=YOUR_DOMAIN.ngrok-free.dev 8000
```

Keep the backend and ngrok processes running. Never expose private model credentials or datasets.

## Repository guide

| Path | Purpose |
|---|---|
| `backend/` | FastAPI routes, queue and GPU worker |
| `frontend/` | Browser interface |
| `config/` | Editable default configuration |
| `docs/` | Setup, architecture, API and deployment notes |
| `models/` | Loader code and manifests; large weights are ignored |
| `tools/` | Integrity and environment checks |
| `tests/` | Smoke tests |
| `provenance/` | Model identity and experiment provenance |

## Checks

```powershell
python -m compileall backend tools
python -m pytest -q
```

This is an inference demonstration, not a training notebook. Accuracy metrics such as precision, recall, F1, IoU, CER, WER and NED require ground truth and are not fabricated for arbitrary uploads. The public demo should be protected or stopped when not in use because it consumes GPU and disk resources.
