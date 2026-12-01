# Models, exact assets and coverage

## Detection

| Model | File under models/yolo/models | Training provenance |
|---|---|---|
| YOLOv8m | yolov8m_icdar_best.pt | Selected evaluated checkpoint, 25-epoch ICDAR run |
| YOLOv9c | yolov9c_icdar_best.pt | Same experiment |
| YOLOv10n | yolov10n_icdar_best.pt | Same experiment |
| YOLO11n | yolo11n_icdar_best.pt | Same experiment |

SHA-256 and byte sizes are preserved in `models/yolo/manifest.json` and `provenance/yolo_original_manifest.json`. These are trained text detectors, not stock COCO weights. The local transfer manifest is the authoritative identity. Target-adapted Au-mstr detector checkpoints from the other computer have not been substituted for these ICDAR weights. If those distinct checkpoints are needed for deployment, obtain their exact weights, semantic class mapping and provenance first.

Class IDs are 0 Arabic, 1 Bangla, 2 Chinese, 3 Japanese, 4 Korean, 5 Latin, 6 Symbols. This is a script taxonomy, not a list of all individual languages. Devanagari is not an ICDAR detector class in this export.

## Recognition

| Engine key | Exact base | Fine-tuned branch |
|---|---|---|
| paddle_vl15 | PaddlePaddle/PaddleOCR-VL-1.5 | paddle_vl15/best.pt |
| paddle_vl16 | PaddlePaddle/PaddleOCR-VL-1.6 | paddle_vl16/best.pt |
| qwen25 | Qwen/Qwen2.5-VL-3B-Instruct | qwen25/best.pt |
| surya | Surya 0.17.1, 2025_09_23 weights | surya/best.pt |
| ppocrv5 | Four native PP-OCRv5 readers | One native best.pt per reader |

All OCR paths are relative to `models/ocr`: bases are in `ocr_base/<engine>`, and selected trained weights in `ocr_finetuned/<engine>/<branch>/best.pt`. `provenance/model_identity.json` records immutable revisions; `provenance/<engine>/training_complete.json` records branch, trial, rank, checkpoint hash and selected source assets.

Large OCR checkpoints are custom low-rank adapter tensors. They are not complete standalone Transformers models. `portable_models.py` constructs the exact base and processor/tokenizer, installs the original `install_lora` implementation, validates adapter keys/shapes/rank/target modules and loads the selected weights with `optimizer=False`. Do not replace that loader with a generic `from_pretrained(best.pt)` or a PEFT adapter loader. Checkpoint optimizer payloads are retained only to preserve original hashes; they are never resumed.

PP-OCRv5 native architecture source is in `paddle_assets/PaddleOCR` and its archive, native base `.pdparams` in `paddle_weights`, dictionaries in `vocab`, and download provenance alongside them. The selected full native trained states and exact architecture/dictionary signatures are verified before use. Its unsuccessful fine-tuning result is preserved for honest comparisons.

| Predicted script | Bundled PP reader |
|---|---|
| Arabic | arabic_PP-OCRv5_mobile_rec |
| Chinese / Japanese | PP-OCRv5_server_rec |
| Korean | korean_PP-OCRv5_mobile_rec |
| Latin / Symbols | latin_PP-OCRv5_mobile_rec; Symbols is a recorded fallback |
| Bangla | Unsupported; result status is unsupported |
| Devanagari | No bundled reader or detector class; do not mislabel it as Latin |

The four general recognizers do not select a reader by class ID in this implementation. Their script accuracy is empirical and is not guaranteed by a language-support claim. Mixed is a dataset image group, not a script ID.

The backend exposes baseline and fine-tuned OCR versions on the same crops. Detection always uses the four trained ICDAR checkpoints. Review the source model/code licenses and redistribution terms before external or commercial deployment; packaging grants no new license. Licenses present in original asset/source folders are preserved.
