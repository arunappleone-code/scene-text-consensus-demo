# Setup on Windows

1. Keep the complete bundle on a local drive with room for its approximately 14.05 GiB of assets, worker environments and output images. Allow 30–40 GiB or more free when setting up environments. A separate full ZIP will require additional storage. No existing virtual environments, credentials or dataset copies are included.
2. Run `python -B tools/verify_bundle.py --full`. It must succeed. `verification/asset_integrity.json` lists every missing/changed file if export is incomplete. Do not delete the original model sources until the complete export has passed.
3. Preserve any working GPU PyTorch installation. Create isolated workers instead of installing a historical lock over it. The source worker Python is 3.13.5; exact framework/package versions are in `environments/*.json` and `*_SOURCE_LOCK.txt`. Those locks are provenance, not a claim that all historical wheels are available on every OS/Python combination.

Example isolated API environment:

```powershell
py -3.13 -m venv environments/runtimes/api
environments/runtimes/api/Scripts/python.exe -m pip install -r environments/requirements-api.txt
```

Create three separate inference environments, named `torch`, `surya` and `paddle` under `environments/runtimes/`. Use the recorded source Python for closest reproduction. A working Python 3.12 controller can launch 3.13 worker executables. Python 3.12 inference workers are a separate compatibility combination and need their own model checks.

Install GPU frameworks into the new environments using the official installers appropriate for the NVIDIA driver. Source-tested PyTorch is 2.14.0+cu130 with torchvision 0.29.0+cu130; source Paddle GPU is 3.3.0. Surya 0.17.1 uses Transformers 4.57.6; the VL/Qwen environment uses Transformers 5.19.0. Do not merge these two Transformers environments. Smaller non-framework runtime dependency lists are provided as `requirements-torch.txt`, `requirements-surya.txt` and `requirements-paddle.txt`; full source package snapshots are also retained.

Before installing non-framework dependencies, save the chosen working framework versions as constraints:

```powershell
$TorchPython='environments/runtimes/torch/Scripts/python.exe'
& $TorchPython -m pip freeze | Select-String '^(torch|torchvision|torchaudio|nvidia-.*)==' | Set-Content environments/torch-constraints.txt
& $TorchPython -m pip install --dry-run -r environments/requirements-torch.txt -c environments/torch-constraints.txt
& $TorchPython -m pip install -r environments/requirements-torch.txt -c environments/torch-constraints.txt
& $TorchPython -m pip check
& $TorchPython -B tools/check_environment.py --framework torch
```

Do the equivalent constraint capture in the isolated Surya environment. In Paddle, capture the installed `paddlepaddle-gpu` and NVIDIA package versions and use `requirements-paddle.txt`. Inspect dry-run output before accepting framework replacement. Dependencies can request GPU framework changes transitively, even when a requirements file omits torch itself. Check CUDA availability rather than relying on the installed toolkit alone.

Edit **config/backend.json**. Paths are relative to the bundle root unless absolute. Set `detector_python` and each `ocr_pythons` entry to the relevant interpreter. Defaults use the runtime paths above. `device: 0` selects detector GPU 0; the preserved OCR loader uses its CUDA default device. To select another GPU consistently, set `CUDA_VISIBLE_DEVICES` before starting the API and keep device 0 inside the restricted process. The tested hardware is NVIDIA RTX 4000 Ada, 20 GB VRAM. General VLM OCR requires GPU PyTorch; do not expect CPU fallback.

Run one offline test per model/version using the appropriate worker:

```powershell
environments/runtimes/torch/Scripts/python.exe -B models/ocr/verify_crop.py --root models/ocr --engine qwen25 --version fine_tuned --class-id 5 --result verification/local_qwen.json
```

Repeat for VL 1.5 and VL 1.6 and for `pretrained`. Use Surya's worker for `surya`. For PP use Paddle's worker and class IDs 0,2,4,5, each version, to cover all four native readers. The verifier disables network and checks adapter tensors. Saved strings demonstrate load/inference functionality, not accuracy. Historical checks are in `models/ocr/verification`; this bundle's newly executed checks belong in top-level `verification`.

Stage Python packages and framework wheels before offline deployment. This bundle includes model assets and version requirements, not a multi-platform wheelhouse or NVIDIA driver. Offline inference does not require network once compatible environments exist.

Start the API:

```powershell
.\Start_Backend.ps1
Get-Content runtime/jobs/.access_token
```

The last command displays the newly generated local token for your client. Never commit or redistribute it. Set `SCENE_TEXT_API_TOKEN` through your deployment environment if you manage credentials externally. Open `http://127.0.0.1:8000/docs`. Run exactly one API worker. A different configuration can be selected with `SCENE_TEXT_CONFIG` pointing to its JSON path.
