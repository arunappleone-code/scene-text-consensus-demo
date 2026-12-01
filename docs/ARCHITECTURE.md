# Architecture and research behavior

```mermaid
flowchart TD
  A[Flutter or web client: original image] --> B[FastAPI: authenticated upload]
  B --> C[Persistent job and single GPU queue]
  C --> D[YOLOv8m]
  C --> E[YOLOv9c]
  C --> F[YOLOv10n]
  C --> G[YOLO11n]
  D --> M1[Binary box mask 1]
  E --> M2[Binary box mask 2]
  F --> M3[Binary box mask 3]
  G --> M4[Binary box mask 4]
  M1 --> V[Pixel sum: integer votes 0 to 4]
  M2 --> V
  M3 --> V
  M4 --> V
  V --> K[C1 / C2 / C3 / C4 masks]
  K --> I[Original image inside mask; outside white]
  I --> R[Predicted-region crops; grayscale research mode]
  R --> O[Selected pretrained or fine-tuned OCR worker]
  O --> X[Unicode text, numbered overlays, JSON, CSV, ZIP]
  V --> X
  X --> B
```

Detection uses source ICDAR-trained weights with confidence >=0.25, image size 640, IoU setting 0.7 and maximum 1,000 detections by default. Each model's own Ultralytics postprocessing is preserved; the common IoU setting does not imply that every architecture performs the same NMS operation. Class order must match the checkpoint manifest.

Coordinates are clipped to original width/height. Non-finite and non-positive boxes are excluded. Rasterization uses floor(left/top) and ceil(right/bottom), with exclusive array slice ends. Overlapping boxes from one detector remain one binary vote. C1–C4 are cumulative thresholds; a four-vote pixel occurs in all four masks. Recognition crop grouping is separate from pixel voting.

The embedded research geometry uses descending-confidence fixed anchors. Boxes with anchor IoU >=0.50 join that group; anchors are not enlarged iteratively. A group's rectangle encloses its members. Script scores sum the strongest confidence-weighted area overlap from each detector for each of seven classes. Lowest class ID wins equal scores. No ground-truth text or scripts are used in inference.

Each consensus mask preserves original pixels inside and turns the outside white. A group is recognized only if its rectangle contains retained consensus pixels. The default crop conversion to grayscale matches the previous app pipeline. No CRAFT or additional learned OCR detector is run. Surya is given the whole crop as its recognition box.

The API and GPU workers use separate Python environments because Paddle, current Transformers and Surya's Transformers versions differ. One job and one inference process run at a time on the GPU. Loading all nine models simultaneously is unnecessary. The controller holds an OS lock to prevent duplicate queue owners. Each stage has a timeout. Finished stages and per-crop recognition results are reused after an interruption when fingerprints match.

C2 remains the previous ICDAR default for presentation; it is not assumed optimal on every new image or dataset. Region ordering is deterministic grouping order, not guaranteed natural reading order. VLMs can hallucinate text when masks remove evidence. Inspect overlays and raw strings alongside model output.
