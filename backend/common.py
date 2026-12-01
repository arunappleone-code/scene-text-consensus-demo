from pathlib import Path
from contextlib import contextmanager
import hashlib, json, os, time

ROOT=Path(__file__).resolve().parents[1]
ENGINES=['ppocrv5','paddle_vl15','paddle_vl16','qwen25','surya']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Windows can run the API launcher and its spawned worker process together.
    # A shared ``state.json.tmp`` lets concurrent writers overwrite each other
    # and makes ReplaceFile fail with WinError 5. Use a process-unique temp file
    # and retry the short antivirus/read-handle window around os.replace.
    tmp=path.with_name(f'{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    last=None
    for _ in range(30):
        try:
            os.replace(tmp,path)
            return
        except PermissionError as exc:
            last=exc;time.sleep(0.1)
    if last:raise last

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(4*2**20),b''):h.update(part)
    return h.hexdigest()

def configuration():
    file=Path(os.environ.get('SCENE_TEXT_CONFIG',ROOT/'config/backend.json')).resolve()
    cfg=read(file)
    for key in ['ocr_root','yolo_root','jobs_root','detector_python']:
        p=Path(cfg[key]);cfg[key]=str((ROOT/p).absolute() if not p.is_absolute() else p)
    cfg['ocr_pythons']={k:str((ROOT/Path(v)).absolute() if not Path(v).is_absolute() else Path(v)) for k,v in cfg['ocr_pythons'].items()}
    cfg['bundle_root']=str(ROOT)
    return cfg

@contextmanager
def file_lock(path,wait_seconds=0):
    """An OS lock releases after a crash; no stale-PID-file deletion is needed."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    f=path.open('a+b');f.seek(0,2)
    if f.tell()==0:f.write(b'0');f.flush()
    start=time.monotonic()
    try:
        while True:
            try:
                f.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except (OSError,BlockingIOError):
                if time.monotonic()-start>=wait_seconds:raise RuntimeError('Another backend owns this run lock')
                time.sleep(.25)
        yield
    finally:
        f.close()

def validate_runtime(cfg,engine):
    for key in ['yolo_root','ocr_root']:
        if not Path(cfg[key]).is_dir():raise ValueError('Missing '+key+'; export assets first')
    for python in [cfg['detector_python'],cfg['ocr_pythons'][engine]]:
        if not Path(python).is_file():raise ValueError('Configure installed worker Python: '+python)
    if not (Path(cfg['ocr_root'])/'PACKAGE_MANIFEST.json').is_file():raise ValueError('OCR export is incomplete')
    # Check required sizes before accepting a job; verification --full checks hashes.
    manifest=read(Path(cfg['ocr_root'])/'PACKAGE_MANIFEST.json')
    for name,meta in manifest['files'].items():
        if name.startswith(('ocr_base/'+engine+'/', 'ocr_finetuned/'+engine+'/')) or (engine=='ppocrv5' and name.startswith('paddle_assets/')):
            p=Path(cfg['ocr_root'])/name
            if not p.is_file() or p.stat().st_size!=meta['bytes']:raise ValueError('Missing/truncated OCR asset: '+name)

def task_fingerprint(cfg,image_path):
    # Model identities are hashes, not workstation-specific absolute paths.
    model_identities={n:sha(Path(cfg[n])/'manifest.json') for n in ['yolo_root']}
    model_identities['ocr']=sha(Path(cfg['ocr_root'])/'PACKAGE_MANIFEST.json')
    keys=['engine','version','confidence','iou','image_size','max_det','ocr_crop_mode','device']
    body={k:cfg[k] for k in keys}
    body.update(models=model_identities,image=sha(image_path),worker=sha(ROOT/'backend/worker.py'))
    return hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
