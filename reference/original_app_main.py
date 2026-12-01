from pathlib import Path
import asyncio, json, secrets, io, time, subprocess, threading, queue
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'config.local.json').read_text())
JOBS=ROOT/'jobs';JOBS.mkdir(exist_ok=True)
TOKEN_FILE=ROOT/'.access_token'
if not TOKEN_FILE.exists():TOKEN_FILE.write_text(secrets.token_urlsafe(32))
TOKEN=TOKEN_FILE.read_text().strip()
Q=queue.Queue(maxsize=4)
def save(p,data):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8');t.replace(p)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def work():
 while True:
  job=Q.get()
  try:
   save(job/'state.json',{'status':'running'})
   cfg=read(job/'config.json')
   with (job/'worker.log').open('a',encoding='utf8') as log:
    for stage in ['detect','recognize']:
     python=cfg['detector_python'] if stage=='detect' else cfg['ocr_pythons'][cfg['engine']]
     subprocess.run([python,'-u',str(ROOT/'worker.py'),str(job),str(job/'config.json'),stage],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=cfg.get('stage_timeout_seconds',3600))
   save(job/'state.json',{'status':'completed'})
  except Exception as exc:save(job/'state.json',{'status':'failed','error':str(exc),'detail':'See worker.log. Completed detection artifacts remain available.'})
  finally:Q.task_done()
@asynccontextmanager
async def lifespan(app):
 for state in JOBS.glob('*/state.json'):
  if read(state)['status'] in ['running','queued']:save(state,{'status':'interrupted','error':'Server restarted; submit image again.'})
 threading.Thread(target=work,daemon=True).start()
 yield
app=FastAPI(title='Scene Text Consensus',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=CONFIG['allowed_origins'],allow_methods=['GET','POST'],allow_headers=['Authorization','Content-Type'])
def auth(request:Request):
 if not secrets.compare_digest(request.headers.get('authorization',''),'Bearer '+TOKEN):raise HTTPException(401,'Access token required')
def folder(id):
 if len(id)!=32 or any(c not in '0123456789abcdef' for c in id):raise HTTPException(404)
 p=JOBS/id
 if not p.is_dir():raise HTTPException(404)
 return p
@app.get('/health')
def health():return {'status':'ok','queued':Q.qsize()}
@app.post('/api/jobs',dependencies=[Depends(auth)],status_code=202)
async def upload(request:Request,engine:str='qwen25'):
 if engine not in CONFIG['ocr_pythons']:raise HTTPException(400,'Unknown OCR engine')
 data=bytearray()
 async for chunk in request.stream():
  data.extend(chunk)
  if len(data)>20*1024*1024:raise HTTPException(413,'Maximum upload 20 MB')
 try:
  image=Image.open(io.BytesIO(data))
  if image.width*image.height>12000000:raise ValueError('Maximum 12 megapixels')
  image=ImageOps.exif_transpose(image).convert('RGB');image.load()
 except Exception as exc:raise HTTPException(400,str(exc))
 if Q.full():raise HTTPException(429,'Queue full; try later')
 id=secrets.token_hex(16);job=JOBS/id;job.mkdir();image.save(job/'original.png')
 save(job/'config.json',{**CONFIG,'engine':engine});save(job/'state.json',{'status':'queued'})
 Q.put_nowait(job)
 return {'id':id}
@app.get('/api/jobs/{id}',dependencies=[Depends(auth)])
def status(id:str):
 job=folder(id);result=read(job/'state.json')
 for name in ['progress','result']:
  if (job/(name+'.json')).exists():result[name]=read(job/(name+'.json'))
 result['files']=[p.name for p in job.iterdir() if p.suffix in ['.png','.zip','.csv','.npy']]
 return result
@app.get('/api/jobs/{id}/files/{name}',dependencies=[Depends(auth)])
def artifact(id:str,name:str):
 job=folder(id);p=job/name
 if p.parent!=job or name in ['config.json','state.json'] or not p.is_file() or p.suffix not in ['.png','.zip','.csv','.npy','.log','.json','.txt']:raise HTTPException(404)
 return FileResponse(p,filename=name)
