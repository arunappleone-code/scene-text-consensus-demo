# API integration

The existing app route names are preserved. Send image bytes directly; this endpoint does not parse a multipart form. Keep all requests on HTTPS outside localhost. The current short-demo configuration does not enforce authentication; restore an access dependency or place the service behind an access gateway before public deployment. `/health` returns only service status/queue counts. OpenAPI and interactive documentation are at `/openapi.json` and `/docs`.

| Method | Route | Meaning |
|---|---|---|
| GET | /api/models | Engine identifiers, versions and coverage |
| POST | /api/jobs?engine=qwen25&version=fine_tuned | Upload raw image bytes; returns HTTP 202 and id |
| GET | /api/jobs/{id} | Persistent stage status, ETA, result and artifact names |
| POST | /api/jobs/{id}/resume | Reuse compatible completed stages/crops after interruption |
| GET | /api/jobs/{id}/files/{name} | Authenticated artifact download |

Example with Python requests:

```python
from pathlib import Path
import requests, time
base='http://127.0.0.1:8000'
headers={}
r=requests.post(base+'/api/jobs',params={'engine':'qwen25','version':'fine_tuned'},
                data=Path('photo.jpg').read_bytes(),
                headers={**headers,'Content-Type':'application/octet-stream'})
r.raise_for_status(); job=r.json()['id']
while True:
    s=requests.get(base+'/api/jobs/'+job,headers=headers);s.raise_for_status()
    state=s.json();print(state.get('progress'),state['status'])
    if state['status'] in ('completed','failed','interrupted'):break
    time.sleep(3)
if state['status']=='completed':
    data=requests.get(base+f'/api/jobs/{job}/files/results.zip',headers=headers)
    data.raise_for_status();Path('results.zip').write_bytes(data.content)
```

Flutter integration uses `http.post(Uri.parse(...), headers: {...}, body: imageBytes)`, reads the returned `id`, then polls the status route. Fetch PNG files with the same bearer header before displaying them. Do not place the token in a URL. For Flutter web, put the exact development/production origin in `allowed_origins`; the example defaults allow localhost:8080. Configure the API base URL outside widget code.

`result.summary` includes input width/height, confidence, per-detector box counts, five exact vote counts and the four consensus pixel counts. `result.recognition.C1` through `.C4` contain region index, detector-derived class, coordinates, routing scores, raw text, normalized text and status. Normalization is Unicode NFC with collapsed whitespace; case, punctuation and diacritics remain. Regions with unsupported PP scripts are explicit, not silent successes.

Each job returns original.png, detector boxes/masks, votes.npy, raw 0–4 votes_integer.png, agreement colour/overlay/brightness images, C1–C4 masks and OCR input images, region crops, numbered recognition images, text JSON/CSV/TXT and results.zip. Agreement colours are 0 black, 1 purple, 2 blue, 3 green, 4 yellow. Brightness represents 0/25/50/75/100% detector support; it is not confidence. Integer PNG values are intentionally very dark in normal image viewers.

When `SCENE_TEXT_S3_BUCKET` is configured, completed jobs upload the original image and all safe result artifacts to S3 with AES-256 server-side encryption. The job response then includes `text`, `result_url`, `text_url` and `result_json_url`; these are time-limited presigned URLs and should be consumed by the client before they expire. The bucket remains private.

Expected errors: 400 invalid image/model; 401 missing token; 409 changed fingerprints or active duplicate; 413 upload too large; 429 queue full; 503 missing assets/interpreter configuration; 507 insufficient disk for another job. The job can fail later for framework or model errors; inspect its local worker.log. Logs and configuration are not downloadable client artifacts. Accuracy metrics remain null without supplied ground truth.
