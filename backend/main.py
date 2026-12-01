"""A bounded, persistent single-GPU API compatible with the earlier app routes."""
from pathlib import Path
from contextlib import asynccontextmanager
import asyncio, io, json, mimetypes, os, queue, secrets, shutil, subprocess, threading, time
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from backend.common import ROOT, ENGINES, configuration, file_lock, read, write, validate_runtime, task_fingerprint

CONFIG=configuration();JOBS=Path(CONFIG['jobs_root'])
Q=queue.Queue(maxsize=CONFIG['queue_size']);STOP=threading.Event();ACTIVE=set();MUTEX=threading.Lock()
TOKEN=''
S3_BUCKET=os.environ.get('SCENE_TEXT_S3_BUCKET','').strip()
S3_PREFIX=os.environ.get('SCENE_TEXT_S3_PREFIX','scene-text').strip('/')
S3_URL_TTL=int(os.environ.get('SCENE_TEXT_S3_URL_TTL','3600'))
S3=None

def s3_key(job,name):
    return f'{S3_PREFIX}/jobs/{job.name}/{name}'

def sync_job_to_s3(job):
    if not S3_BUCKET:
        return {}
    if S3 is None:
        raise RuntimeError('S3 is configured but the boto3 client is unavailable')
    uploaded=[]
    for path in sorted(job.iterdir()):
        if path.name == 'config.json' or path.name.startswith('.') or not path.is_file():
            continue
        if path.name in ['state.json','progress.json','tasks.json'] or path.suffix not in ['.png','.npy','.csv','.txt','.zip','.json']:
            continue
        key=s3_key(job,path.name)
        content_type=mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        S3.upload_file(str(path),S3_BUCKET,key,ExtraArgs={'ContentType':content_type,'ServerSideEncryption':'AES256'})
        uploaded.append(path.name)
    def url(name):
        return S3.generate_presigned_url('get_object',Params={'Bucket':S3_BUCKET,'Key':s3_key(job,name)},ExpiresIn=S3_URL_TTL)
    return {'bucket':S3_BUCKET,'prefix':S3_PREFIX,'expires_in_seconds':S3_URL_TTL,
            'uploaded_files':uploaded,'result_url':url('results.zip'),
            'text_url':url('recognized_text.txt'),'result_json_url':url('result.json')}

def state(job,**values):write(job/'state.json',{'updated_unix':time.time(),**values})

def process_job(job):
    cfg=read(job/'config.json')
    with file_lock(JOBS/'gpu.lock',wait_seconds=60):
        state(job,status='running')
        with (job/'worker.log').open('a',encoding='utf-8') as log:
            for stage in ['detect','recognize']:
                if (job/(stage+'.complete.json')).exists():continue
                python=cfg['detector_python'] if stage=='detect' else cfg['ocr_pythons'][cfg['engine']]
                command=[python,'-B','-u',str(ROOT/'backend/worker.py'),str(job),str(job/'config.json'),stage]
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,
                    timeout=cfg['stage_timeout_seconds'],env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1'})
        text=(job/'recognized_text.txt').read_text(encoding='utf-8') if (job/'recognized_text.txt').exists() else ''
        s3=sync_job_to_s3(job)
        state(job,status='completed',text=text,s3=s3,
              result_url=s3.get('result_url',f'/api/jobs/{job.name}/files/results.zip'),
              text_url=s3.get('text_url',f'/api/jobs/{job.name}/files/recognized_text.txt'),
              result_json_url=s3.get('result_json_url',f'/api/jobs/{job.name}/files/result.json'))

def consume():
    while not STOP.is_set():
        try:job=Q.get(timeout=.5)
        except queue.Empty:continue
        try:process_job(job)
        except Exception as exc:state(job,status='failed',error=str(exc),detail='Check worker.log; use the resume endpoint after correcting the cause.')
        finally:
            with MUTEX:ACTIVE.discard(job.name)
            Q.task_done()

def enqueue(job):
    with MUTEX:
        if job.name in ACTIVE:raise HTTPException(409,'Job is already queued or running')
        try:Q.put_nowait(job)
        except queue.Full:raise HTTPException(429,'Queue is full; retry later')
        ACTIVE.add(job.name)

@asynccontextmanager
async def lifespan(app):
    global TOKEN,S3
    JOBS.mkdir(parents=True,exist_ok=True)
    # One API process owns this queue. Start uvicorn with exactly one worker.
    with file_lock(JOBS/'api.lock'):
        token_path=JOBS/'.access_token'
        supplied=os.environ.get('SCENE_TEXT_API_TOKEN')
        if supplied:TOKEN=supplied
        else:
            if not token_path.exists():token_path.write_text(secrets.token_urlsafe(32),encoding='utf-8')
            TOKEN=token_path.read_text('utf-8').strip()
        if S3_BUCKET:
            try:
                import boto3
                S3=boto3.client('s3')
            except Exception as exc:
                raise RuntimeError(f'S3 is configured but boto3 could not be initialized: {exc}')
        for path in JOBS.glob('*/state.json'):
            try:
                if read(path).get('status') in ['running','queued']:
                    state(path.parent,status='interrupted',detail='Resume this job to reuse completed stages and OCR crops.')
            except (ValueError,OSError):continue
        STOP.clear();thread=threading.Thread(target=consume,daemon=True);thread.start()
        yield
        # Wait for the active child before releasing the single-GPU lock.
        STOP.set();await asyncio.to_thread(thread.join)

app=FastAPI(title='Pixel Consensus and Multilingual OCR',version='1.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=CONFIG['allowed_origins'],
                   allow_methods=['GET','POST'],allow_headers=['Authorization','Content-Type'])

def auth(request:Request):
    # Public demo mode: the ngrok URL is the access boundary. Anyone who has
    # the URL can submit an image and use the local GPU. Add authentication
    # back before exposing this service beyond a short demonstration.
    return True

def folder(id):
    if len(id)!=32 or any(c not in '0123456789abcdef' for c in id):raise HTTPException(404,'Unknown job')
    path=JOBS/id
    if not path.is_dir():raise HTTPException(404,'Unknown job')
    return path

def output_file(p):
    # Logs/configuration/credentials are never public artifacts.
    return p.is_file() and p.suffix in ['.png','.npy','.csv','.txt','.zip','.json'] and p.name not in {
        'config.json','state.json','progress.json','tasks.json','detect.complete.json','recognize.complete.json'} and not p.name.startswith('.')

@app.get('/health')
def health():return {'status':'ok','queued':Q.qsize(),'active_jobs':len(ACTIVE)}

@app.get('/api/models',dependencies=[Depends(auth)])
def models():
    return {'detectors':['YOLOv8m','YOLOv9c','YOLOv10n','YOLO11n'],'ocr_engines':ENGINES,
            'versions':['pretrained','fine_tuned'],'default_engine':CONFIG['default_engine'],
            'source':'Selected ICDAR2017 experiment checkpoints','ppocr_unsupported_scripts':['Bangla','Devanagari']}

@app.post('/api/jobs',dependencies=[Depends(auth)],status_code=202)
async def upload(request:Request,engine:str='qwen25',version:str='fine_tuned'):
    if engine not in ENGINES or version not in ['pretrained','fine_tuned']:raise HTTPException(400,'Unknown model/version')
    try:validate_runtime(CONFIG,engine)
    except ValueError as exc:raise HTTPException(503,str(exc))
    if shutil.disk_usage(JOBS).free<CONFIG['minimum_free_bytes']:raise HTTPException(507,'Insufficient storage for a new job')
    if Q.full():raise HTTPException(429,'Queue is full; retry later')
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>CONFIG['max_upload_bytes']:raise HTTPException(413,'Upload exceeds the configured byte limit')
        data.extend(chunk)
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.width*opened.height>CONFIG['max_image_pixels']:raise ValueError('Image exceeds the pixel limit')
            image=ImageOps.exif_transpose(opened).convert('RGB');image.load()
    except Exception as exc:raise HTTPException(400,'Invalid image: '+str(exc))
    job=JOBS/secrets.token_hex(16);job.mkdir();image.save(job/'original.png')
    cfg={**CONFIG,'engine':engine,'version':version};cfg['input_fingerprint']=task_fingerprint(cfg,job/'original.png')
    write(job/'config.json',cfg);state(job,status='queued')
    try:enqueue(job)
    except HTTPException:
        state(job,status='interrupted',detail='Queue filled before submission; retry through resume.');raise
    return {'id':job.name,'status_url':f'/api/jobs/{job.name}'}

@app.get('/api/jobs/{id}',dependencies=[Depends(auth)])
def status(id:str):
    job=folder(id);result=read(job/'state.json')
    for name in ['progress','result']:
        if (job/(name+'.json')).exists():result[name]=read(job/(name+'.json'))
    result['files']=sorted(p.name for p in job.iterdir() if output_file(p))
    return result

@app.post('/api/jobs/{id}/resume',dependencies=[Depends(auth)],status_code=202)
def resume(id:str):
    job=folder(id);saved=read(job/'config.json');current={**CONFIG,'engine':saved['engine'],'version':saved['version']}
    try:validate_runtime(current,saved['engine'])
    except ValueError as exc:raise HTTPException(503,str(exc))
    if task_fingerprint(current,job/'original.png')!=saved['input_fingerprint']:
        raise HTTPException(409,'Inputs/settings/code changed; submit a new image to preserve the old result')
    if read(job/'state.json').get('status')=='completed':return {'id':id,'status':'completed'}
    # Refresh only runtime executable/asset locations, never model or inference settings.
    write(job/'config.json',{**current,'input_fingerprint':saved['input_fingerprint']})
    enqueue(job);return {'id':id,'status':'queued'}

@app.get('/api/jobs/{id}/files/{name}',dependencies=[Depends(auth)])
def artifact(id:str,name:str):
    job=folder(id);path=(job/name).resolve()
    if path.parent!=job.resolve() or not output_file(path):raise HTTPException(404,'Unknown artifact')
    return FileResponse(path,filename=name)

# Serve the demo UI from the same origin as the API. This lets one ngrok
# endpoint expose both the frontend and /api routes without a second public URL.
FRONTEND=ROOT/'frontend'
if FRONTEND.is_dir():
    app.mount('/',StaticFiles(directory=str(FRONTEND),html=True),name='frontend')
