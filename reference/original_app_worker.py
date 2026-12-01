"""One GPU process at a time; exact exported ICDAR adapters, no training."""
import sys,os,json,time,hashlib,zipfile,csv,io
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
def write(p,x):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def run(job,config,stage):
 job=Path(job);start=time.time();ocr_root=Path(config['ocr_root']);sys.path.insert(0,str(ocr_root))
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
 import portable_models
 ns,_=portable_models.worker_namespace(ocr_root)
 def progress(message,done,total):write(job/'progress.json',{'stage':stage,'message':message,'done':done,'total':total,'elapsed_seconds':round(time.time()-start,1),'updated':time.time()})
 image=Image.open(job/'original.png').convert('RGB');w,h=image.size
 if stage=='detect':
  import torch
  from ultralytics import YOLO
  manifest=json.loads((Path(config['yolo_root'])/'manifest.json').read_text())
  saved={};detections={}
  for i,entry in enumerate(manifest['models']):
   checkpoint=Path(config['yolo_root'])/entry['file']
   if sha(checkpoint)!=entry['sha256']:raise ValueError('Changed checkpoint: '+str(checkpoint))
   progress('Running '+entry['variant'],i,4)
   model=YOLO(str(checkpoint));expected=manifest['source_classes']
   if list(model.names.values())!=expected:raise ValueError('Detector class order differs from ICDAR mapping')
   result=model.predict(image,imgsz=640,conf=.25,iou=.7,max_det=1000,device=config['device'],verbose=False)[0]
   boxes=[];mask=np.zeros((h,w),np.uint8);overlay=image.copy();draw=ImageDraw.Draw(overlay)
   for xyxy,conf,cls in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
    a=np.asarray(xyxy,dtype=float);a[[0,2]]=a[[0,2]].clip(0,w);a[[1,3]]=a[[1,3]].clip(0,h)
    if a[2]<=a[0] or a[3]<=a[1]:continue
    boxes.append({'xyxy':a.tolist(),'confidence':float(conf),'class_id':int(cls)})
    x1,y1=np.floor(a[:2]).astype(int);x2,y2=np.ceil(a[2:]).astype(int);mask[y1:y2,x1:x2]=1
    draw.rectangle(a.tolist(),outline='#00bc73',width=2);draw.text((x1,y1),f'{expected[int(cls)]} {conf:.2f}',fill='#00bc73')
   key=entry['key'];saved[key]={'input':boxes};detections[key]=boxes
   overlay.save(job/f'{key}_boxes.png');Image.fromarray(mask*255).save(job/f'{key}_mask.png')
   del model,result
   if torch.cuda.is_available():torch.cuda.empty_cache()
  votes,groups=ns['geometry']({'id':'input','width':w,'height':h},saved,.25)
  np.save(job/'votes.npy',votes);Image.fromarray(votes).save(job/'votes_integer.png')
  palette=np.array([[0,0,0],[122,55,170],[46,110,210],[30,165,85],[255,224,45]],np.uint8)
  colour=Image.fromarray(palette[votes]);colour.save(job/'agreement_colour.png')
  Image.blend(image,colour,.45).save(job/'agreement_overlay.png');Image.fromarray(np.rint(votes/4*255).astype('uint8')).save(job/'agreement_brightness.png')
  tasks=[];coverage={}
  for k in range(1,5):
   m=votes>=k;coverage[f'C{k}']=int(m.sum());Image.fromarray(m.astype('uint8')*255).save(job/f'C{k}_mask.png')
   masked=Image.fromarray(np.where(m[:,:,None],np.asarray(image),255).astype('uint8'));masked.save(job/f'C{k}_OCR_input.png')
   for j,g in enumerate(groups):
    x1,y1=np.floor(g['xyxy'][:2]).astype(int);x2,y2=np.ceil(g['xyxy'][2:]).astype(int)
    if not m[y1:y2,x1:x2].any():continue
    name=f'C{k}_crop_{j}.png';ns['grayscale'](masked.crop((x1,y1,x2,y2))).save(job/name)
    tasks.append({'consensus':f'C{k}','index':j,'class_id':g['class_id'],'xyxy':g['xyxy'],'crop':name})
  write(job/'tasks.json',tasks);write(job/'detections.json',detections)
  write(job/'summary.json',{'width':w,'height':h,'confidence_threshold':.25,'exact_vote_counts':np.bincount(votes.ravel(),minlength=5).tolist(),'consensus_pixels':coverage,'detection_counts':{k:len(v) for k,v in detections.items()},'ocr_engine':config.get('engine','qwen25'),'recommended_consensus':'C2','metrics':None,'metrics_note':'Ground truth was not supplied. Precision, recall, F1, IoU, CER, WER and NED cannot be computed from predictions alone.'})
  progress('Detection and consensus complete',4,4)
 else:
  tasks=json.loads((job/'tasks.json').read_text());predictions={f'C{k}':[] for k in range(1,5)}
  engine=config.get('engine','qwen25'); progress('Loading '+engine,0,len(tasks));model=None; active_class=None
  try:
   if tasks and engine!='ppocrv5':model=portable_models.load_ocr(ocr_root,engine,'fine_tuned')
   for i,t in enumerate(tasks):
    progress(f"Recognizing {t['consensus']} region {t['index']}",i,len(tasks))
    if engine=='ppocrv5':
     if t['class_id']==1:
      predictions[t['consensus']].append({**t,'script':'Bangla','text':'','normalized_text':'','status':'unsupported'});continue
     if active_class!=t['class_id']:
      if model is not None:model.close()
      model=portable_models.load_ocr(ocr_root,engine,'fine_tuned',t['class_id']);active_class=t['class_id']
    raw=model.infer(Image.open(job/t['crop']).convert('RGB'),t['class_id'])
    predictions[t['consensus']].append({**t,'script':portable_models.CLASSES[t['class_id']],'text':raw,'normalized_text':ns['norm'](raw)})
  finally:
   if model is not None:model.close()
  for key,preds in predictions.items():
   overlay=image.copy();draw=ImageDraw.Draw(overlay)
   for i,p in enumerate(preds):
    draw.rectangle(p['xyxy'],outline='#ff9d00',width=3);draw.text(tuple(p['xyxy'][:2]),str(i+1),fill='#ff9d00')
   overlay.save(job/f'{key}_recognition.png')
  write(job/'recognition.json',predictions)
  with (job/'recognized_text.csv').open('w',encoding='utf-8-sig',newline='') as f:
   wr=csv.writer(f);wr.writerow(['Consensus','Region','Predicted_script','Recognized_text','x1','y1','x2','y2'])
   for key,preds in predictions.items():
    for i,p in enumerate(preds):wr.writerow([key,i+1,p['script'],p['text'],*p['xyxy']])
  write(job/'result.json',{'summary':json.loads((job/'summary.json').read_text()),'recognition':predictions})
  (job/'README.txt').write_text('Raw model predictions. Region numbers link overlays to recognition.json and recognized_text.csv. Ck means votes >= k. Each model votes at most once per pixel. C2 is the selected default from the previous ICDAR experiment, not a universal optimum. No ground truth: accuracy metrics unavailable. OCR crops use the original grayscale protocol. Output text is not a reliable reading-order transcription of the complete image.\n')
  with zipfile.ZipFile(job/'results.zip','w',zipfile.ZIP_DEFLATED) as z:
   for p in job.iterdir():
    if p.suffix in ['.png','.npy','.json','.csv','.txt'] and p.name not in ['state.json','progress.json']:z.write(p,p.name)
  progress('Complete',len(tasks),len(tasks))
if __name__=='__main__':
 config=json.loads(Path(sys.argv[2]).read_text());run(sys.argv[1],config,sys.argv[3])
