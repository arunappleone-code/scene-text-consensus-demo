# SceneText Consensus Demo

FastAPI + browser application for the multilingual scene-text research pipeline. An uploaded image is processed by YOLOv8m, YOLOv9c, YOLOv10n and YOLO11n. Their box masks are combined pixel-wise into vote values 0--4, and C1/C2/C3/C4 retain pixels receiving at least 1/2/3/4 votes. The selected OCR engine then recognizes the retained regions.

Available OCR engines in the complete private bundle are PP-OCRv5, PaddleOCR-VL 1.5, PaddleOCR-VL 1.6, Qwen2.5-VL-3B and Surya 0.17.1.

## What is in this GitHub repository?

This repository contains the application code, configuration templates, documentation, manifests, tests and a small synthetic example. It intentionally does **not** contain the multi-gigabyte model weights, foundation models or runtime job outputs. Those files are excluded by `.gitignore` and must be restored from the private research bundle.

Restore these directories before expecting real inference:

```text
models/yolo/models/
models/ocr/ocr_base/
models/ocr/ocr_finetuned/
models/ocr/paddle_assets/
```

Do not commit model checkpoints, datasets, credentials, `.env` files or `runtime/` jobs to a public repository.

## 1. Prerequisites

For GPU inference, use Windows with:

- NVIDIA driver compatible with the chosen CUDA-enabled PyTorch/Paddle installation
- Python 3.12 or the source-compatible Python documented in `docs/SETUP_WINDOWS.md`
- Git for Windows
- At least 30--40 GB free disk space after model assets and environments are restored
- An NVIDIA GPU; the tested source machine used an RTX 4000 Ada with 20 GB VRAM

The application is not a CPU fallback implementation. The detector and OCR workers require their compatible GPU frameworks.

## 2. Clone the repository

### PowerShell

```powershell
cd C:\Users\YOUR_USER\Documents
git clone https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### Command Prompt (CMD)

```bat
cd /d C:\Users\YOUR_USER\Documents
git clone https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

## 3. Restore the private model bundle

Copy the ignored model directories into the cloned repository, preserving the exact relative paths. Do not rename model folders or copy only `best.pt`; the OCR foundation weights, adapters, tokenizers, dictionaries and source-compatible loaders are all required.

After copying, run the integrity check from PowerShell:

```powershell
python -B tools/verify_bundle.py --full
```

The private bundle’s manifests and verification reports should pass before inference is attempted.

## 4. Create environments and install dependencies

The project keeps separate environments because PaddleOCR and the Torch/Transformers OCR engines have incompatible dependency combinations. Do not install all OCR requirements into one environment.

### API environment

```powershell
py -3.12 -m venv environments\runtimes\api
environments\runtimes\api\Scripts\python.exe -m pip install --upgrade pip
environments\runtimes\api\Scripts\python.exe -m pip install -r environments\requirements-api.txt
environments\runtimes\api\Scripts\python.exe -m pip install -r environments\requirements-test.txt
```

### Torch/YOLO/VL/Qwen environment

Install the GPU build of PyTorch using the official command appropriate for the installed NVIDIA driver, then install the project packages:

```powershell
py -3.12 -m venv environments\runtimes\torch
environments\runtimes\torch\Scripts\python.exe -m pip install --upgrade pip
REM Install the matching CUDA PyTorch wheel from pytorch.org before continuing.
environments\runtimes\torch\Scripts\python.exe -m pip install -r environments\requirements-torch.txt
```

This environment runs YOLOv8m/YOLOv9c/YOLOv10n/YOLO11n, PaddleOCR-VL 1.5, PaddleOCR-VL 1.6 and Qwen2.5-VL.

### Surya environment

Surya uses its own Transformers compatibility range:

```powershell
py -3.12 -m venv environments\runtimes\surya
environments\runtimes\surya\Scripts\python.exe -m pip install --upgrade pip
REM Install a compatible GPU PyTorch wheel first.
environments\runtimes\surya\Scripts\python.exe -m pip install -r environments\requirements-surya.txt
```

### PaddleOCR environment

Install the CUDA-enabled PaddlePaddle build appropriate for the installed CUDA/driver, then:

```powershell
py -3.12 -m venv environments\runtimes\paddle
environments\runtimes\paddle\Scripts\python.exe -m pip install --upgrade pip
REM Install the matching paddlepaddle-gpu package from PaddlePaddle's official index.
environments\runtimes\paddle\Scripts\python.exe -m pip install -r environments\requirements-paddle.txt
```

Do not replace a working GPU PyTorch installation blindly. Run the environment checks after installing frameworks:

```powershell
environments\runtimes\torch\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
environments\runtimes\paddle\Scripts\python.exe -c "import paddle; print(paddle.is_compiled_with_cuda(), paddle.device.get_device())"
```

For the full compatibility discussion and source package versions, read `docs/SETUP_WINDOWS.md`.

## 5. Configure paths

Copy the template if a machine-specific configuration is required:

```powershell
Copy-Item config\backend.json config\backend.local.json
```

Edit `config/backend.local.json` and set the Python executable paths. Paths may be absolute or relative to the repository root. The important settings are:

- `device`: detector GPU index, normally `0`
- `detector_python`: Torch/Ultralytics environment
- `ocr_pythons.ppocrv5`: Paddle environment
- `ocr_pythons.paddle_vl15`, `paddle_vl16`, `qwen25`: Torch environment
- `ocr_pythons.surya`: Surya environment
- `confidence`: detector confidence threshold, default `0.25`
- `max_image_pixels`: upload safety limit, default 12 million pixels

## 6. Start the server

### Recommended: one unified server (PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\Start_On_Source_PC.ps1 -Port 8000
```

Open:

```text
http://127.0.0.1:8000
```

The same FastAPI process serves the frontend, API routes and generated artifacts.

### Recommended: one unified server (CMD)

```bat
powershell -ExecutionPolicy Bypass -File .\Start_On_Source_PC.ps1 -Port 8000
```

### Older two-port local layout

```powershell
powershell -ExecutionPolicy Bypass -File .\Start_Localhost.ps1
```

Then open `http://127.0.0.1:8080`. This starts the browser static server on port 8080 and the API on port 8000.

Check that the API is alive:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected result:

```text
status: ok
```

Run exactly one API worker because the job queue and GPU lock are intentionally single-owner.

## 7. Use the web interface

1. Open the local URL.
2. Select an OCR engine.
3. Select `Fine-tuned` or `Pretrained` weights.
4. Upload a JPG, PNG or WEBP image.
5. Wait for detection and recognition to finish.
6. Review the agreement colour map, C1--C4 masks, OCR input crops and recognized text.
7. Download the generated result ZIP if required.

The colour map is black for 0 votes, purple for 1, blue for 2, green for 3 and yellow for 4.

## 8. Optional ngrok sharing

Start the local server first, then in another terminal:

```powershell
ngrok config add-authtoken YOUR_NGROK_AUTHTOKEN
ngrok http 8000
```

For an assigned domain:

```powershell
ngrok http --domain=YOUR_DOMAIN.ngrok-free.dev 8000
```

Keep both processes running. The free ngrok plan may show a browser warning page before the demo. Public exposure allows visitors to consume the GPU and disk; add authentication or an access gateway before a permanent public deployment.

## 9. Run checks and tests

```powershell
python -m compileall backend tools
python -m pytest -q
```

For a model load/inference smoke test, use the corresponding environment and `models/ocr/verify_crop.py`. These checks verify loading and one synthetic crop; they are not accuracy evaluations.

## 10. Stop the application

- Press `Ctrl+C` in the API PowerShell window.
- Press `Ctrl+C` in the ngrok window, if it is running.
- Close the optional static frontend server window.

Jobs are written under `runtime/jobs/`. This directory is ignored by Git and can grow over time; remove old jobs only when their outputs are no longer needed.

## Repository guide

| Path | Purpose |
|---|---|
| `backend/` | FastAPI routes, queue and GPU worker |
| `frontend/` | Browser interface |
| `config/` | Editable configuration templates |
| `docs/` | Architecture, setup, API, deployment and GitHub notes |
| `models/` | Loader code/manifests; private weights are ignored |
| `tools/` | Integrity and environment checks |
| `tests/` | Smoke tests |
| `provenance/` | Model identity and experiment provenance |
| `examples/` | Small synthetic output example |

## Research limitations

This is an inference demonstration, not a training notebook. Precision, recall, F1, IoU, CER, WER and NED require ground truth and are not fabricated for arbitrary uploads. The current short-demo configuration does not enforce an access token; do not expose it to an untrusted audience without adding authentication.
