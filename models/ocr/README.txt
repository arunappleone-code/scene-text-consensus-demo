COMPLETE OCR MODEL EXPORT FOR AU-MSTR

This package contains the exact pretrained baselines and selected ICDAR-fine-tuned checkpoints for PP-OCRv5, PaddleOCR-VL 1.5, PaddleOCR-VL 1.6, Qwen2.5-VL-3B-Instruct and Surya 0.17.1 (2025_09_23 weights). See provenance/model_identity.json for immutable source revisions and provenance/*/training_complete.json for selection records.

Extract the COMPLETE ZIP into any writable directory. BUNDLE_ROOT is the directory containing PACKAGE_MANIFEST.json and portable_models.py. Keep base models, adapters and Paddle assets together. The selected best.pt files are unchanged originals. They contain historical optimizer state internally; this is retained to preserve exact checkpoint hashes, but fine-tuned loading always uses optimizer=False. No optimizer is resumed and no training is run.

Load with portable_models.load_ocr(BUNDLE_ROOT, engine, version, class_id), where version is pretrained or fine_tuned. Use model.infer(PIL_RGB_crop,class_id) and finally model.close(). All models use the same original-colour perspective-corrected polygon crops. No learned text detector is called; Surya is supplied the complete crop as its recognition box.

Engine names: ppocrv5, paddle_vl15, paddle_vl16, qwen25, surya.
Original class IDs: 0 Arabic, 1 Bangla, 2 Chinese, 3 Japanese, 4 Korean, 5 Latin, 6 Symbols.
PP readers: Arabic -> arabic_PP-OCRv5_mobile_rec; Latin/Symbols -> latin_PP-OCRv5_mobile_rec; Korean -> korean_PP-OCRv5_mobile_rec; Chinese/Japanese -> PP-OCRv5_server_rec. Bangla is unsupported. Devanagari is unsupported by this bundled PP mapping. Do not substitute another reader. Mixed is an image-group name, not a script: region-level routing needs verified visual script labels. Symbols uses the Latin fallback.
The four general recognizers do not route by class_id in this implementation. Passing class_id=5 is only an API placeholder, not an assertion that the crop is Latin. Bengali/Devanagari accuracy on Au-mstr is unmeasured. ICDAR fine-tuning did not include Devanagari. PP-OCRv5's unsuccessful fine-tuned checkpoint is intentionally retained for honest comparison.

Read environments/SETUP_WINDOWS.txt. Historical locks document the source, not a prescription to overwrite the destination's working Python 3.12 GPU PyTorch. Separate worker environments can be invoked by the existing controller. No Python virtual environment, drivers or package wheel cache is bundled.

Run verify_bundle(root) before use. verification/ contains executed offline tests from a clean extraction, including exact failures. A successful synthetic crop test proves load/inference functionality, not recognition accuracy. Check the report rather than assuming every model passed. The verification script can be rerun on the destination with the matching Python executable.

Au-mstr evaluation is ground-truth polygon-crop recognition only. No YOLO, C1-C4, training or additional learned detector. There is no verified polygon-to-transcription mapping available in the reviewed local files; see provenance/AU_MSTR_ANNOTATIONS.txt. Do not generate ground truth from OCR predictions. Export reference/prediction pairs, exact accuracy, CER, WER, per-region NED and pooled NED with coverage and exclusions.

PACKAGE_MANIFEST.json lists all packaged files except itself, with byte counts and SHA-256. The final ZIP checksum is in a sibling .sha256 file (a ZIP cannot contain its own final checksum). No dataset images, credentials, API keys, YOLO weights or trial/last checkpoints are included.
