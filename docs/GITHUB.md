# Publishing this project on GitHub

The repository is prepared as a code-first public project. The `.gitignore` excludes trained weights, foundation models, runtime jobs, archives, datasets, personal sample images and secrets. Keep the complete model bundle private.

## First push

Install Git for Windows, open PowerShell in this folder, and run:

```powershell
git init
git add .
git status
git commit -m "Initial scene-text consensus demo"
git branch -M main
git remote add origin https://github.com/<account>/<repository>.git
git push -u origin main
```

Before committing, inspect `git status` and confirm no `.pt`, `.safetensors`, `.pdparams`, dataset, token or runtime file is staged. GitHub’s normal file limit is not a substitute for model storage; use a private release, object storage or a separate secure transfer for the complete models.

## Reproducing the full demo

Clone the repository, restore the four YOLO checkpoints and OCR assets into the paths listed in the root README, configure the machine-specific interpreters, then run `Start_On_Source_PC.ps1`. The public repository intentionally documents the pipeline without distributing the multi-gigabyte research assets.
