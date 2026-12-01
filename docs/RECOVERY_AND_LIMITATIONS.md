# Recovery and limits

Model export is resumable. `tools/export_assets.py` checks byte sizes and source hashes, writes a separate .partial file and atomically renames a successful copy. It stops at a disk reserve. `Resume_Asset_Export.ps1` reuses already matching files. It never deletes or changes original assets. A partial bundle still depends on those originals; consult `verification/asset_integrity.json` and never present it as complete.

After API restart, running/queued jobs become interrupted. Use the resume route. Completed detection is skipped; completed OCR crops are reused, and recognition outputs are rebuilt. Model identities, input, settings and worker code are fingerprinted. Changed settings require a new submission. Resume can refresh interpreter and bundle locations without changing the inference identity. Unfinished individual crops are retried. A stage timeout records a failed job; fix the cause and resume rather than launching another concurrent GPU process.

No timeout can guarantee that every native GPU operation will recover in-process. Workers run as separate subprocesses; the stage timeout lets the controller terminate a stuck worker. After a driver failure or a GPU stuck outside the process, inspect the NVIDIA process/driver state before retrying. Disk errors, interrupted power and missing framework libraries remain external failure conditions.

If all masks are empty, the result can legitimately contain no regions and no text. Region indices are identifiers, not character or word scores. The confidence threshold is detector confidence; the OCR JSON does not invent an OCR confidence for engines that do not expose one through the preserved loader. Raw VLM text can include mistaken content; inspect original pixels.

Predictions alone cannot produce precision/recall/F1, IoU, CER, WER or NED. Evaluating those requires trustworthy ground-truth polygons/transcriptions, declared ignored-region rules and the research matching/scoring protocol. Au-mstr image-group transcripts from earlier provisional results do not become verified word-level ground truth by being packaged here.

Exact baseline weights, selected adapters, native dictionaries and source manifests are preserved. Python packages are specified but not bundled as installed environments. Re-run load checks on each destination. The historical verification report is not a new verification of this app bundle.
