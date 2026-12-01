"""Sequential detection / recognition using only bundled research weights."""
from pathlib import Path
import os, sys, time, json, csv, zipfile, math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
from backend.common import ROOT, read, write, sha

def run(job,config,stage):
    started=time.monotonic();job=Path(job);ocr_root=Path(config['ocr_root'])
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1')
    sys.path.insert(0,str(ocr_root))
    import portable_models
    ns,_=portable_models.worker_namespace(ocr_root)
    image=Image.open(job/'original.png').convert('RGB');w,h=image.size
    def progress(message,done,total):
        elapsed=time.monotonic()-started
        write(job/'progress.json',{'stage':stage,'message':message,'done':done,'total':total,
            'elapsed_seconds':round(elapsed,1),'eta_seconds':round(elapsed*(total-done)/done) if done else None,
            'eta_note':'Elapsed average for this stage; model-loading time can affect the estimate.',
            'updated_unix':time.time()})
    if stage=='detect':
        import torch
        from ultralytics import YOLO
        manifest=read(Path(config['yolo_root'])/'manifest.json')
        if len(manifest['models'])!=4:raise ValueError('Exactly four detectors are required')
        saved={};detections={};all_masks=[]
        for i,entry in enumerate(manifest['models']):
            checkpoint=Path(config['yolo_root'])/entry['file']
            if sha(checkpoint)!=entry['sha256']:raise ValueError('Detector hash mismatch: '+entry['variant'])
            progress('Running '+entry['variant'],i,4)
            model=YOLO(str(checkpoint))
            if [model.names[k] for k in sorted(model.names)]!=manifest['source_classes']:
                raise ValueError('Detector class semantics/order differ from the training manifest')
            result=model.predict(image,imgsz=config['image_size'],conf=config['confidence'],iou=config['iou'],
                                 max_det=config['max_det'],device=config['device'],verbose=False)[0]
            boxes=[];mask=np.zeros((h,w),np.uint8);overlay=image.copy();draw=ImageDraw.Draw(overlay)
            for xyxy,confidence,cls in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
                a=np.asarray(xyxy,dtype=float)
                if not np.isfinite(a).all():continue
                a[[0,2]]=a[[0,2]].clip(0,w);a[[1,3]]=a[[1,3]].clip(0,h)
                if confidence<config['confidence'] or a[2]<=a[0] or a[3]<=a[1]:continue
                boxes.append({'xyxy':a.tolist(),'confidence':float(confidence),'class_id':int(cls)})
                x1,y1=np.floor(a[:2]).astype(int);x2,y2=np.ceil(a[2:]).astype(int)
                mask[y1:y2,x1:x2]=1  # A detector contributes at most one vote per pixel.
                draw.rectangle(a.tolist(),outline='#00bc73',width=2)
                draw.text((x1,y1),f'{manifest["source_classes"][int(cls)]} {confidence:.2f}',fill='#00bc73')
            key=entry['key'];saved[key]={'input':boxes};detections[key]=boxes;all_masks.append(mask)
            overlay.save(job/f'{key}_boxes.png');Image.fromarray(mask*255).save(job/f'{key}_mask.png')
            del model,result
            if torch.cuda.is_available():torch.cuda.empty_cache()
        votes,groups=ns['geometry']({'id':'input','width':w,'height':h},saved,config['confidence'])
        if not np.array_equal(votes,np.stack(all_masks).sum(0)):raise ValueError('Rasterization disagrees with research geometry')
        np.save(job/'votes.npy',votes);Image.fromarray(votes).save(job/'votes_integer.png')
        palette=np.array([[0,0,0],[122,55,170],[46,110,210],[30,165,85],[255,224,45]],np.uint8)
        colour=Image.fromarray(palette[votes]);colour.save(job/'agreement_colour.png')
        blended=np.asarray(Image.blend(image,colour,.45)).copy();blended[votes==0]=np.asarray(image)[votes==0]
        Image.fromarray(blended).save(job/'agreement_overlay.png')
        Image.fromarray(np.rint(votes/4*255).astype('uint8')).save(job/'agreement_brightness.png')
        coverage={};tasks=[]
        for k in range(1,5):
            selected=votes>=k;coverage[f'C{k}']=int(selected.sum())
            Image.fromarray(selected.astype('uint8')*255).save(job/f'C{k}_mask.png')
            masked=Image.fromarray(np.where(selected[:,:,None],np.asarray(image),255).astype('uint8'))
            masked.save(job/f'C{k}_OCR_input.png')
            for j,group in enumerate(groups):
                x1,y1=np.floor(group['xyxy'][:2]).astype(int);x2,y2=np.ceil(group['xyxy'][2:]).astype(int)
                if not selected[y1:y2,x1:x2].any():continue
                name=f'C{k}_crop_{j}.png';crop=masked.crop((x1,y1,x2,y2))
                if config['ocr_crop_mode']=='paper_grayscale':crop=ns['grayscale'](crop)
                crop.save(job/name)
                tasks.append({'consensus':f'C{k}','index':j,'class_id':group['class_id'],
                              'routing_scores':group['routing_scores'],'xyxy':group['xyxy'],'crop':name})
        write(job/'tasks.json',tasks);write(job/'detections.json',detections)
        write(job/'summary.json',{'width':w,'height':h,'confidence_threshold':config['confidence'],
            'exact_vote_counts':np.bincount(votes.ravel(),minlength=5).tolist(),'consensus_pixels':coverage,
            'detection_counts':{k:len(v) for k,v in detections.items()},'ocr_engine':config['engine'],
            'ocr_version':config['version'],'crop_mode':config['ocr_crop_mode'],
            'recommended_consensus':'C2','metrics':None,
            'metrics_note':'Ground truth was not supplied. Accuracy metrics require reference annotations.'})
        progress('Detection and consensus complete',4,4)
    elif stage=='recognize':
        tasks=read(job/'tasks.json');engine=config['engine'];model=None;active_class=None
        cache=job/'recognition_cache';cache.mkdir(exist_ok=True)
        predictions={f'C{k}':[] for k in range(1,5)}
        try:
            for i,task in enumerate(tasks):
                progress(f'Recognizing {task["consensus"]} region {task["index"]}',i,len(tasks))
                cached=cache/f'{task["consensus"]}_{task["index"]}.json'
                if cached.exists():
                    row=read(cached)
                    if row.get('input_fingerprint')!=config['input_fingerprint']:raise ValueError('Incompatible cached OCR output')
                    predictions[task['consensus']].append(row['prediction']);continue
                status='completed';raw=''
                if engine=='ppocrv5' and task['class_id']==1:status='unsupported'
                else:
                    if model is None or (engine=='ppocrv5' and active_class!=task['class_id']):
                        if model is not None:model.close()
                        progress('Loading '+engine,i,len(tasks))
                        model=portable_models.load_ocr(ocr_root,engine,config['version'],task['class_id'])
                        active_class=task['class_id']
                    raw=model.infer(Image.open(job/task['crop']).convert('RGB'),task['class_id'])
                    if not isinstance(raw,str):raise TypeError('Recognizer must return Unicode text')
                row={**task,'script':portable_models.CLASSES[task['class_id']],
                     'text':raw,'normalized_text':ns['norm'](raw),'status':status}
                write(cached,{'input_fingerprint':config['input_fingerprint'],'prediction':row})
                predictions[task['consensus']].append(row)
        finally:
            if model is not None:model.close()
        for key,preds in predictions.items():
            overlay=image.copy();draw=ImageDraw.Draw(overlay)
            for i,row in enumerate(preds):
                draw.rectangle(row['xyxy'],outline='#ff9d00',width=3)
                draw.text(tuple(row['xyxy'][:2]),str(i+1),fill='#ff9d00')
            overlay.save(job/f'{key}_recognition.png')
        write(job/'recognition.json',predictions)
        with (job/'recognized_text.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['Consensus','Region','Predicted_script','Recognized_text','Status','x1','y1','x2','y2'])
            for key,rows in predictions.items():
                for i,row in enumerate(rows):writer.writerow([key,i+1,row['script'],row['text'],row['status'],*row['xyxy']])
        lines=[]
        for key,rows in predictions.items():
            lines.append(key)
            lines.extend(f'{i+1}. [{r["script"]}] {r["text"] or "(no text)"} ({r["status"]})' for i,r in enumerate(rows))
            lines.append('')
        (job/'recognized_text.txt').write_text('\n'.join(lines),encoding='utf-8')
        write(job/'result.json',{'summary':read(job/'summary.json'),'recognition':predictions})
        (job/'README.txt').write_text('Region numbers link recognition overlays to Unicode text in recognized_text.txt, CSV and JSON. Ck means votes >= k. Each model votes once per pixel. C2 is the previous ICDAR default, not a universal optimum. No supplied ground truth means no accuracy scores. OCR crop mode is recorded in summary.json. White mask boundaries and detector errors can affect OCR. Region order is grouping order, not a guaranteed reading-order transcription.\n',encoding='utf-8')
        with zipfile.ZipFile(job/'results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(job.iterdir()):
                if path.suffix in ['.png','.npy','.json','.csv','.txt'] and path.name not in ['config.json','state.json','progress.json','tasks.json'] and '.complete.' not in path.name:
                    z.write(path,path.name)
        progress('Complete',len(tasks),len(tasks))
    else:raise ValueError('Unknown pipeline stage')
    write(job/(stage+'.complete.json'),{'input_fingerprint':config['input_fingerprint'],'elapsed_seconds':time.monotonic()-started})

if __name__=='__main__':run(sys.argv[1],read(sys.argv[2]),sys.argv[3])
