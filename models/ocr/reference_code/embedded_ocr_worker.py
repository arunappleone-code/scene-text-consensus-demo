"""Shared experiment code; embedded verbatim in the standalone notebook at build time."""
from pathlib import Path
import json, hashlib, os, sys, time, random, math, unicodedata, copy
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

CLASSES = ['Arabic','Bangla','Chinese','Japanese','Korean','Latin','Symbols']
ENGINES = ['ppocrv5','paddle_vl15','paddle_vl16','qwen25','surya']
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.name=='status.json':x={'pid':os.getpid(),'updated_utc':time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),**x}
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).split())
def distance(a,b):
    v=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        n=[i]
        for j,y in enumerate(b,1):n.append(min(n[-1]+1,v[j]+1,v[j-1]+(x!=y)))
        v=n
    return v[-1]
def recognition_counts(gt,pred):
    a,b=norm(gt),norm(pred)
    return dict(Regions=1,Correct=int(a==b),Character_Errors=distance(a,b),GT_Characters=len(a),
                Word_Errors=distance(a.split(),b.split()),GT_Words=len(a.split()))
def metrics(rows):
    fields=['Regions','Correct','Character_Errors','GT_Characters','Word_Errors','GT_Words','TP','FP','FN']
    d={k:sum(r.get(k,0) for r in rows) for k in fields}
    div=lambda a,b:a/b if b else None
    d.update(Word_Accuracy=div(d['Correct'],d['Regions']),CER=div(d['Character_Errors'],d['GT_Characters']),WER=div(d['Word_Errors'],d['GT_Words']))
    if any('TP' in r for r in rows):
        d.update(Precision=div(d['TP'],d['TP']+d['FP']),Recall=div(d['TP'],d['TP']+d['FN']),F1=div(2*d['TP'],2*d['TP']+d['FP']+d['FN']))
        d['Spatial_Word_Accuracy']=d.pop('Word_Accuracy')
    else:
        for k in ['TP','FP','FN']:d.pop(k)
    return d
def crop_quad(image,polygon):
    import cv2
    p=np.asarray(polygon,np.float32).reshape(4,2);tl,tr,br,bl=p
    w=max(int(np.linalg.norm(br-bl)),int(np.linalg.norm(tr-tl)));h=max(int(np.linalg.norm(tr-br)),int(np.linalg.norm(tl-bl)))
    if min(w,h)<1:raise ValueError('Degenerate crop')
    dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
    return Image.fromarray(cv2.warpPerspective(np.asarray(image),cv2.getPerspectiveTransform(p,dst),(w,h)))
def grayscale(im):
    import cv2
    return Image.fromarray(cv2.cvtColor(np.asarray(im.convert('RGB')),cv2.COLOR_RGB2GRAY)).convert('RGB')
def augment(im,rng):
    im=ImageEnhance.Brightness(im).enhance(rng.uniform(.85,1.15))
    im=ImageEnhance.Contrast(im).enhance(rng.uniform(.85,1.15))
    if rng.random()<.15:im=im.filter(ImageFilter.GaussianBlur(rng.uniform(.1,.5)))
    return im
def check_sources(records,image_key='image',label_key='label',label_hash='label_hash'):
    for r in records:
        for key,h in [(image_key,'image_hash'),(label_key,label_hash)]:
            if sha(r[key])!=r[h]:raise ValueError('Changed source: '+r[key])

def prepare(config):
    root=Path(config['output']);project=Path(config['project']);exp=Path(config['experiment'])
    root.mkdir(parents=True,exist_ok=True)
    frozen=read(project/'outputs/prepared/frozen.json');audit=read(project/'outputs/audit/manifest.json')
    ids={r['id'] for r in frozen['records'] if r['split']=='train'}
    train=[r for r in audit['records'] if r['id'] in ids]
    assert len(train)==len(ids) and all(r['split']=='train' and not r['excluded'] for r in train)
    eval_input=read(exp/'OCR_Consensus_Results/pilot_20_gt_recognition_diagnostic/inputs.json')
    validation=eval_input['selected_records']
    if len(validation)!=20 or sum(len(r['gt']) for r in validation)!=83:raise ValueError('Expected the original 20 images / 83 objects')
    sources={str(p):sha(p) for p in [project/'outputs/prepared/frozen.json',project/'outputs/audit/manifest.json',exp/'evaluation_records.json']}
    inventory={}
    for r,labelkey in [(r,'label') for r in train]+[(r,'polygon_label') for r in validation]:
        for p in [r['image'],r[labelkey]]:
            s=Path(p).stat();inventory[p]=[s.st_size,s.st_mtime_ns]
    signature=digest({'config':config,'sources':sources,'validation':validation,'inventory':inventory})
    existing=root/'data.json'
    if existing.exists():
        result=read(existing)
        if result['signature']!=signature:raise ValueError('Settings or inputs changed; use a new RUN_TAG')
        for row in result['rows']:
            if sha(row['crop'])!=row['crop_hash']:raise ValueError('Prepared crop changed: '+row['crop'])
        print('Reusing prepared training/development split and 83-object selection.')
        return result
    print('Verifying retained training sources and saved validation annotations (no dataset re-audit).',flush=True)
    check_sources(train);check_sources(validation,label_key='polygon_label',label_hash='polygon_hash')
    for r in validation:
        lines=Path(r['polygon_label']).read_text(encoding='utf-8-sig').splitlines()
        for g in r['gt']:
            fields=lines[g['source_polygon_line']-1].split(',',9)
            if len(fields)!=10 or fields[8].strip()!=CLASSES[g['class_id']] or fields[9]!=g['raw_text'] or not np.allclose(np.array(fields[:8],float),g['polygon'],atol=1e-6,rtol=0):raise ValueError('Validation text/polygon source mapping changed')
    # Join duplicate groups AND identical decoded image hashes before splitting.
    parent={r['id']:r['id'] for r in train}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    seen={}
    for r in train:
        for token in [('group',r.get('group_id')),('pixels',r.get('pixel_hash')),('hash',r['image_hash'])]:
            if token[1] is None:continue
            if token in seen:parent[find(r['id'])]=find(seen[token])
            else:seen[token]=r['id']
    groups=defaultdict(list)
    for r in train:groups[find(r['id'])].append(r)
    keys=sorted(groups);rng=random.Random(config['seed']);rng.shuffle(keys)
    development=set();n=0
    for key in keys:
        if n>=math.ceil(.1*len(train)):break
        development.add(key);n+=len(groups[key])
    val_hash={r['image_hash'] for r in read(exp/'evaluation_records.json')}
    if any(r['image_hash'] in val_hash for r in train):raise ValueError('Training/validation image leakage')
    rows=[];excluded=[]
    for idx,r in enumerate(train):
        lines=Path(r['label']).read_text(encoding='utf-8-sig').splitlines()
        split='development' if find(r['id']) in development else 'train'
        im=None
        for o in r['objects']:
            fields=lines[o['line']-1].split(',',9)
            if len(fields)!=10 or fields[8].strip()!=CLASSES[o['class_id']] or not np.allclose(np.array(fields[:8],float),o['polygon'],atol=1e-6,rtol=0):raise ValueError('Training source polygon mapping changed')
            text=norm(fields[9]);uid=r['id']+'_'+str(o['line'])
            if text in ('','###'):
                excluded.append({'id':uid,'reason':'unreadable/blank'});continue
            if im is None:im=grayscale(Image.open(r['image']))
            p=root/'data/crops'/f'{uid}.png';p.parent.mkdir(parents=True,exist_ok=True)
            crop_quad(im,o['polygon']).save(p)
            rows.append({'id':uid,'image_id':r['id'],'group':find(r['id']),'split':split,'class_id':o['class_id'],
                         'text':text,'raw_text':fields[9],'crop':str(p),'crop_hash':sha(p),'source_line':o['line']})
        if idx%200==0:print(f'Prepared {idx+1}/{len(train)} training images',flush=True)
    for split in ['train','development']:
        if {r['class_id'] for r in rows if r['split']==split}!=set(range(7)):raise ValueError('Missing script in split')
    data={'signature':signature,'config':config,'sources':sources,'inventory':inventory,'rows':rows,'validation':validation,'exclusions':excluded}
    write(existing,data);write(root/'settings.json',config)
    return data

def box_iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));i=x*y
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i) if i else 0.
def predictions_for(config,records):
    exp=Path(config['experiment']);out={};metadata=read(exp/'experiment.json')
    for model in ['yolov8','yolov9','yolov10','yolov11']:
        p=exp/'models'/model/'evaluation/predictions.json';j=read(p);complete=read(p.parent/'complete.json')
        if complete['files']['predictions.json']!=sha(p) or j['signature']['config_hash']!=digest(metadata):raise ValueError('Prediction integrity failed')
        out[model]=j['predictions']
    return out
def geometry(record,saved,threshold=.25):
    w,h=record['width'],record['height'];masks=[];boxes=[]
    for mi,model in enumerate(saved):
        mask=np.zeros((h,w),bool)
        for pi,p in enumerate(saved[model][record['id']]):
            if p['confidence']<threshold:continue
            a=np.array(p['xyxy'],float)
            if not np.isfinite(a).all():raise ValueError('Non-finite prediction')
            a[[0,2]]=np.clip(a[[0,2]],0,w);a[[1,3]]=np.clip(a[[1,3]],0,h)
            if a[2]<=a[0] or a[3]<=a[1]:continue
            x1,y1=np.floor(a[:2]).astype(int);x2,y2=np.ceil(a[2:]).astype(int)
            mask[y1:y2,x1:x2]=True
            boxes.append({**p,'xyxy':a.tolist(),'model':mi,'index':pi})
        masks.append(mask)
    # Fixed anchor groups: never grow the anchor, avoiding transitive merging.
    remaining=sorted(boxes,key=lambda p:(-p['confidence'],p['model'],p['index']));groups=[]
    while remaining:
        anchor=remaining.pop(0);members=[anchor]+[p for p in remaining if box_iou(anchor['xyxy'],p['xyxy'])>=.5]
        remaining=[p for p in remaining if box_iou(anchor['xyxy'],p['xyxy'])<.5]
        a=np.array([p['xyxy'] for p in members]);rect=[float(a[:,0].min()),float(a[:,1].min()),float(a[:,2].max()),float(a[:,3].max())]
        scores=np.zeros((4,7));area=(rect[2]-rect[0])*(rect[3]-rect[1])
        for p in boxes:
            b=p['xyxy'];over=max(0,min(rect[2],b[2])-max(rect[0],b[0]))*max(0,min(rect[3],b[3])-max(rect[1],b[1]))/area
            scores[p['model'],p['class_id']]=max(scores[p['model'],p['class_id']],p['confidence']*over)
        groups.append({'xyxy':rect,'class_id':int(scores.sum(0).argmax()),'routing_scores':scores.sum(0).tolist()})
    return np.stack(masks).sum(0).astype(np.uint8),groups
def rect_polygon(a):
    a=list(map(float,a));return [a[0],a[1],a[2],a[1],a[2],a[3],a[0],a[3]]
def polygon_mask(poly,w,h):
    import cv2
    a=np.zeros((h,w),np.uint8);cv2.fillPoly(a,[np.rint(np.array(poly).reshape(-1,2)).astype(np.int32)],1);return a.astype(bool)
def matching(ious,allowed):
    from scipy.optimize import linear_sum_assignment
    if not ious.size:return []
    r,c=linear_sum_assignment(np.where(allowed,min(ious.shape)+1+ious,0),maximize=True)
    return [(int(i),int(j)) for i,j in zip(r,c) if allowed[i,j]]
def pipeline_score(record,pred):
    gt=record['gt'];w,h=record['width'],record['height'];gm=[polygon_mask(g['polygon'],w,h) for g in gt]
    pm=[polygon_mask(p['polygon'],w,h) for p in pred];keep=[];ignored=[]
    for j,m in enumerate(pm):
        readable=any((m&g).sum()/max(1,(m|g).sum())>=.5 for g in gm)
        ignore=any((m&polygon_mask(g['polygon'],w,h)).sum()/max(1,m.sum())>=.5 for g in record.get('ignored',[]))
        (ignored if ignore and not readable else keep).append(j)
    pred=[pred[j] for j in keep];pm=[pm[j] for j in keep]
    ious=np.zeros((len(gt),len(pred)));exact=np.zeros_like(ious,bool)
    for i,g in enumerate(gt):
        for j,p in enumerate(pred):ious[i,j]=(gm[i]&pm[j]).sum()/max(1,(gm[i]|pm[j]).sum());exact[i,j]=norm(g['raw_text'])==norm(p['text'])
    correct=matching(ious,(ious>=.5)&exact);spatial=matching(ious,ious>=.5);sm=dict(spatial)
    correct_gt={i for i,j in correct};correct_pred={j for i,j in correct};used={j for i,j in spatial};rows=[]
    for i,g in enumerate(gt):
        j=sm.get(i);p=pred[j] if j is not None else None
        rows.append({'Class':CLASSES[g['class_id']],'GT_Text':g['raw_text'],'OCR_Text':p['text'] if p else '',
                     'GT_Index':g['gt_index'],'Prediction_Index':j,'IoU':float(ious[i,j]) if j is not None else None,
                     **recognition_counts(g['raw_text'],p['text'] if p else ''),'TP':int(i in correct_gt),'FN':int(i not in correct_gt),'FP':0})
    for j,p in enumerate(pred):
        rows.append({'Class':CLASSES[p['class_id']],'GT_Text':'','OCR_Text':p['text'],'Prediction_Index':j,'TP':0,'FN':0,'FP':int(j not in correct_pred),
                     'Character_Errors':len(norm(p['text'])) if j not in used else 0,'Word_Errors':len(norm(p['text']).split()) if j not in used else 0})
    for row in rows:
        if 'GT_Index' in row:row['Result']='correct' if row['TP'] else 'missed or wrong text'
        else:row['Result']='correct' if not row['FP'] else 'extra or wrong text'
    return rows,ignored

def report(config):
    import pandas as pd
    from docx import Document
    root=Path(config['output']);all_rows=[];status=[];history=[]
    for e in ENGINES:
        f=root/e/'evaluation.json'
        status.append({'Model':e,'Status':'complete' if f.exists() else 'not evaluated'})
        if f.exists():all_rows.extend(read(f)['rows'])
        for p in (root/e).glob('**/history.json'):
            history.extend([{'Model':e,'Trial':str(p.parent.relative_to(root/e)),**r} for r in read(p)])
    frame=pd.DataFrame(all_rows);tables={}
    if not frame.empty:
        for name,keys in [('Overall',['Model','Version','View','Consensus']),('Per_Class',['Model','Version','View','Consensus','Class']),('Per_Image',['Model','Version','View','Consensus','Image_Name'])]:
            tables[name]=[]
            for key,g in frame.groupby(keys,sort=False):
                numeric=g.to_dict('records')
                # Remove absent count keys rather than converting missing P/R/F1 into zeros.
                numeric=[{k:v for k,v in row.items() if not isinstance(v,float) or not math.isnan(v)} for row in numeric]
                tables[name].append({**dict(zip(keys,key)),**metrics(numeric)})
        tables['Text_Comparison']=all_rows
        overall=pd.DataFrame(tables['Overall']);deltas=[]
        for key,g in overall.groupby(['Model','View','Consensus']):
            versions={r['Version']:r for r in g.to_dict('records')}
            if set(versions)=={'pretrained','fine_tuned'}:
                a,b=versions['pretrained'],versions['fine_tuned'];d=dict(zip(['Model','View','Consensus'],key))
                for k in ['Word_Accuracy','WER','CER','Precision','Recall','F1']:
                    if k in a and pd.notna(a[k]) and pd.notna(b[k]):d[k+'_before']=a[k];d[k+'_after']=b[k];d[k+'_change']=b[k]-a[k]
                deltas.append(d)
        tables['Before_After']=deltas
    tables.update(Training=history,Run_Status=status,Settings=[{'Setting':k,'Value':str(v)} for k,v in config.items()])
    if all_rows:
        summary=[]
        for engine in ENGINES:
            rows=[r for r in tables['Overall'] if r['Model']==engine and r['View']=='GT' and r['Consensus']=='Original']
            versions={r['Version']:r for r in rows};entry={'Model':engine,'Scope':'Same 83 annotated objects, original-image GT crops'}
            for version,label in [('pretrained','Before'),('fine_tuned','After')]:
                for metric in ['Word_Accuracy','WER','CER']:entry[label+'_'+metric]=versions.get(version,{}).get(metric)
            if len(versions)==2:entry['Accuracy_Change']=entry['After_Word_Accuracy']-entry['Before_Word_Accuracy']
            else:entry['Status']='Not yet complete'
            summary.append(entry)
        tables['Summary']=summary
    tables['How_to_Read']=[{'Metric':k,'Meaning':v} for k,v in {
        'Word_Accuracy':'Exact normalized text regions / annotated regions. Higher is better. A region may contain multiple words.',
        'WER':'Word insertions + deletions + substitutions / GT whitespace-separated words. Lower is better; may exceed 1. For scripts without spaces this is often a region-level token error, so read CER alongside it.',
        'CER':'Unicode character edits / GT Unicode characters. Lower is better; may exceed 1. Case, punctuation and diacritics count.',
        'Precision / Recall / F1':'Predicted-region pipeline only. Exact text AND polygon IoU >= 0.50 required, one-to-one matching. Wrong text causes FP and FN.',
        'GT / GT_masked':'Recognition diagnostic using annotated polygons and scripts. These are not end-to-end detection scores.',
        'Pipeline':'Predicted YOLO region crops, predicted script routing, no second learned text detector. Spatial matching determines WER/CER; missing text is deletions, extra text insertions.',
        'PP-OCRv5':'Bangla remains unsupported, recorded as empty predictions for all-class coverage scores. Supported-script results must also be consulted.',
        'Before_After':'After minus before. Negative WER/CER change is an improvement; positive accuracy/F1 change is an improvement.',
        'Scope':'20 fixed validation images / 83 annotated objects. Training uses separate training data; development controls checkpoint selection. Small pilot, not an independent test set.',
        'Blank':'Metric has a zero denominator or the model has not finished. It is not a zero score.'}.items()]
    if all_rows:
        tables['Supported_Scripts']=[]
        for key,g in frame.query("not (Model == 'ppocrv5' and Class == 'Bangla')").groupby(['Model','Version','View','Consensus']):
            numeric=[{k:v for k,v in row.items() if not isinstance(v,float) or not math.isnan(v)} for row in g.to_dict('records')]
            tables['Supported_Scripts'].append({**dict(zip(['Model','Version','View','Consensus'],key)),**metrics(numeric)})
        winners=[]
        for key,g in pd.DataFrame(tables['Per_Class']).groupby(['Version','View','Consensus','Class']):
            field='F1' if key[1]=='Pipeline' else 'Word_Accuracy'
            candidates=g[g[field].notna()]
            if key[3]=='Bangla':candidates=candidates[candidates['Model']!='ppocrv5']
            if candidates.empty:continue
            best=candidates.sort_values([field,'CER'],ascending=[False,True]).iloc[0].to_dict()
            winners.append({**dict(zip(['Version','View','Consensus','Class'],key)),'Best_observed_model':best['Model'],'Metric':field,'Score':best[field],'CER':best['CER'] if pd.notna(best['CER']) else None,'Models_completed':len(g),'Note':'Best among completed runs; pilot sample only'})
        tables['Best_Per_Class']=winners
    names={'ppocrv5':'PP-OCRv5 recognizers','paddle_vl15':'PaddleOCR-VL 1.5','paddle_vl16':'PaddleOCR-VL 1.6','qwen25':'Qwen2.5-VL-3B','surya':'Surya 0.17.1'}
    for table in tables.values():
        for row in table:
            if 'Model' in row:row['Model']=names.get(row['Model'],row['Model'])
            if 'Best_observed_model' in row:row['Best_observed_model']=names.get(row['Best_observed_model'],row['Best_observed_model'])
    with pd.ExcelWriter(root/'OCR_Before_After.xlsx',engine='openpyxl') as writer:
        from openpyxl.styles import Font,PatternFill,Alignment
        order=['How_to_Read','Summary','Before_After','Overall','Supported_Scripts','Per_Class','Best_Per_Class','Per_Image','Text_Comparison','Training','Run_Status','Settings']
        for name in order:
            if name not in tables:continue
            rows=tables[name]
            pd.DataFrame(rows).to_excel(writer,sheet_name=name,index=False);pd.DataFrame(rows).to_csv(root/f'{name}.csv',index=False,encoding='utf-8-sig')
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                header=str(col[0].value);ws.column_dimensions[col[0].column_letter].width=46 if header in ['GT_Text','OCR_Text','Meaning','Value'] else 25
                for c in col:
                    if isinstance(c.value,str):c.data_type='s'
                    if isinstance(c.value,(float,int)) and any(k in str(col[0].value) for k in ['Accuracy','Precision','Recall','F1','WER','CER']):c.number_format='0.00%'
                    c.alignment=Alignment(vertical='top',wrap_text=True)
                col[0].font=Font(bold=True,color='FFFFFF');col[0].fill=PatternFill('solid',fgColor='284B63')
    write(root/'report.json',tables)
    doc=Document();doc.add_heading('OCR: before and after training',0)
    doc.add_paragraph('This workbook compares the original OCR weights with the weights fine-tuned on our training images. The same 83 annotated objects are used for both versions.')
    for r in tables['How_to_Read']:doc.add_paragraph(r['Metric']+': '+r['Meaning'])
    doc.add_paragraph('Overall scores pool error counts. They are not averages of image percentages. Pretrained and fine-tuned results use the same inputs and inference settings. No improvement is assumed.')
    doc.save(root/'How_to_Read_Results.docx')
    print(root/'OCR_Before_After.xlsx')

"""Model adapters. This source is embedded in the delivered notebook."""
PROMPT='Read the text in this cropped image. Return only the exact text, preserving its original language, case and punctuation. Do not translate, explain or complete missing text.'
HF_IDS={'paddle_vl15':'PaddlePaddle/PaddleOCR-VL-1.5','paddle_vl16':'PaddlePaddle/PaddleOCR-VL-1.6','qwen25':'Qwen/Qwen2.5-VL-3B-Instruct'}
PP_BRANCHES={'Arabic':'arabic_PP-OCRv5_mobile_rec','Chinese':'PP-OCRv5_server_rec','Japanese':'PP-OCRv5_server_rec',
             'Korean':'korean_PP-OCRv5_mobile_rec','Latin':'latin_PP-OCRv5_mobile_rec','Symbols':'latin_PP-OCRv5_mobile_rec'}

def model_path(config,engine):
    manifest=read(Path(config['experiment'])/'OCR_Consensus_Results/ocr_candidate_models/manifest.json')
    entry=manifest['surya' if engine=='surya' else HF_IDS[engine]]
    for name,expected in entry['files'].items():
        if sha(Path(entry['directory'])/name)!=expected:raise ValueError('Model checksum mismatch: '+name)
    return entry['directory']

def install_lora(model,rank):
    """Explicit low-rank linear residuals; no reliance on a model-specific PEFT wrapper."""
    import torch
    class LinearLoRA(torch.nn.Module):
        def __init__(self,base):
            super().__init__();self.base=base;self.scale=2.
            self.lora_a=torch.nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
            self.lora_b=torch.nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
            torch.nn.init.kaiming_uniform_(self.lora_a,a=math.sqrt(5))
        @property
        def weight(self):return self.base.weight
        @property
        def bias(self):return self.base.bias
        def forward(self,x):return self.base(x)+torch.nn.functional.linear(torch.nn.functional.linear(x,self.lora_a),self.lora_b)*self.scale
    for p in model.parameters():p.requires_grad=False
    names=[]
    for name,module in list(model.named_modules()):
        if not isinstance(module,torch.nn.Linear):continue
        # All attention and MLP linears, excluding vocabulary/classification heads.
        if not any(s in name.lower() for s in ['attn','attention','mlp','feed_forward','feedforward']):continue
        if any(s in name for s in ['lm_head','bbox_head']):continue
        parent,_,leaf=name.rpartition('.');owner=model.get_submodule(parent) if parent else model
        setattr(owner,leaf,LinearLoRA(module));names.append(name)
    if not names:raise RuntimeError('No LoRA targets found; refusing a training run with no adapted layers')
    return names

class TorchOCR:
    def __init__(self,config,engine,rank=16,lr=1e-5):
        import torch
        self.torch=torch;self.engine=engine;self.config=config;self.rank=rank
        torch.manual_seed(config['seed']);random.seed(config['seed']);np.random.seed(config['seed'])
        if not torch.cuda.is_available():raise RuntimeError('GPU PyTorch is required; the setup cell preserves your installed PyTorch')
        path=model_path(config,engine)
        manifest=read(Path(config['experiment'])/'OCR_Consensus_Results/ocr_candidate_models/manifest.json')
        self.asset_signature=digest(manifest['surya' if engine=='surya' else HF_IDS[engine]])
        if engine=='surya':
            from surya.foundation import FoundationPredictor
            from surya.recognition import RecognitionPredictor
            self.foundation=FoundationPredictor(checkpoint=path)
            self.model=self.foundation.model;self.processor=self.foundation.processor
            self.recognizer=RecognitionPredictor(self.foundation)
        else:
            from transformers import AutoProcessor,AutoModelForImageTextToText
            self.model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda')
            kw={'min_pixels':256*28*28,'max_pixels':512*28*28} if engine=='qwen25' else {}
            self.processor=AutoProcessor.from_pretrained(path,local_files_only=True,**kw)
        self.targets=install_lora(self.model,rank)
        if hasattr(self.model,'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        if hasattr(self.model.config,'use_cache'):self.model.config.use_cache=False
        self.parameters=[p for p in self.model.parameters() if p.requires_grad]
        self.optimizer=torch.optim.AdamW(self.parameters,lr=lr,weight_decay=.01)
        self.base_lr=lr;self.optimizer.zero_grad(set_to_none=True)
    def supported(self,c):return True
    def pack(self,image,text=None):
        torch=self.torch
        if self.engine=='surya':
            from surya.common.surya.processor.schema import ImageInput,TextInput
            from surya.common.surya.schema import TaskNames
            from surya.common.util import get_top_scripts,SCRIPT_TOKEN_MAPPING
            im=self.processor.scale_to_fit(np.asarray(image.convert('RGB'),np.float32),max_size=(1024,512))
            target=''.join(SCRIPT_TOKEN_MAPPING[s] for s in get_top_scripts(text))+text
            batch=self.processor([{'task':TaskNames.ocr_with_boxes,'inputs':[ImageInput(type='image',image=im,rotated=False),TextInput(type='text',text=''),TextInput(type='text',text=target)]}],padding_side='right')
            labels=batch['input_ids'].clone()
            for token in [self.processor.pad_token_id,self.processor.bos_token_id[TaskNames.ocr_with_boxes],self.processor.eoi_token_id,self.processor.image_token_id]:labels[labels==token]=-100
            batch['labels']=labels
        else:
            messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':PROMPT if self.engine=='qwen25' else 'OCR:'}]}]
            kw={} if self.engine=='qwen25' else {'images_kwargs':{'size':{'shortest_edge':getattr(self.processor.image_processor,'min_pixels',None) or self.processor.image_processor.size['shortest_edge'],'longest_edge':1280*28*28}}}
            batch=self.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',**kw)
            if text is not None:
                n=batch['input_ids'].shape[-1]
                messages.append({'role':'assistant','content':[{'type':'text','text':text}]})
                batch=self.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,return_dict=True,return_tensors='pt',**kw)
                batch['labels']=batch['input_ids'].clone();batch['labels'][:,:n]=-100
        if batch['input_ids'].shape[-1]>self.config['max_sequence_tokens']:raise ValueError('Training sequence exceeds configured limit; increase MAX_SEQUENCE_TOKENS. No silent truncation.')
        return {k:v.to('cuda') if hasattr(v,'to') else v for k,v in batch.items()}
    def train_step(self,image,text,scale):
        self.model.train();batch=self.pack(image,text)
        with self.torch.autocast('cuda',dtype=self.torch.bfloat16):
            if self.engine=='surya':
                # Surya's forward does not calculate image embeddings itself.
                # Match its native prefill path, retaining gradients through vision.
                batch['image_embeddings']=self.model.get_image_embeddings(batch.pop('image_tiles'),batch.pop('grid_thw'),encoder_chunk_size=4096)
                batch['cache_position']=self.foundation.get_cache_position(batch['input_ids'].shape[1],batch['attention_mask'],prefill=True)
            loss=self.model(**batch).loss
        if not self.torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
        (loss/scale).backward();return float(loss.detach())
    def step(self,fraction):
        self.torch.nn.utils.clip_grad_norm_(self.parameters,1.,error_if_nonfinite=True)
        multiplier=min(1.,max(.01,fraction/.05)) if fraction<.05 else .1+.9*(1+math.cos(math.pi*(fraction-.05)/.95))/2
        for group in self.optimizer.param_groups:group['lr']=self.base_lr*multiplier
        self.optimizer.step();self.optimizer.zero_grad(set_to_none=True)
    def infer(self,image,class_id):
        self.model.eval()
        with self.torch.inference_mode():
            if self.engine=='surya':
                r=self.recognizer([image],task_names=['ocr_with_boxes'],bboxes=[[[0,0,image.width,image.height]]],recognition_batch_size=1,sort_lines=False,math_mode=False,max_tokens=self.config['max_new_tokens'])[0]
                return ' '.join(x.text for x in r.text_lines)
            batch=self.pack(image);ids=self.model.generate(**batch,max_new_tokens=self.config['max_new_tokens'],do_sample=False)
            return self.processor.decode(ids[0,batch['input_ids'].shape[-1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    def save(self,path,state):
        torch=self.torch
        payload={'adapter':{n:p.detach().cpu() for n,p in self.model.named_parameters() if p.requires_grad},'optimizer':self.optimizer.state_dict(),
                 'state':state,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'targets':self.targets,'rank':self.rank}
        p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');torch.save(payload,t);t.replace(p)
    def load(self,path,optimizer=True):
        j=self.torch.load(path,map_location='cpu',weights_only=False)
        if j['targets']!=self.targets or j['rank']!=self.rank:raise ValueError('Adapter architecture changed')
        params=dict(self.model.named_parameters())
        with self.torch.no_grad():
            for n,v in j['adapter'].items():params[n].copy_(v)
        if optimizer:
            self.optimizer.load_state_dict(j['optimizer']);self.torch.set_rng_state(j['rng']);self.torch.cuda.set_rng_state_all(j['cuda_rng']);random.setstate(j['python_rng']);np.random.set_state(j['numpy_rng'])
        return j['state']
    def close(self):
        import gc
        self.model=None;self.optimizer=None;self.parameters=[]
        self.foundation=None;self.recognizer=None;gc.collect();self.torch.cuda.empty_cache()

class PaddleOCRTrain:
    """Native trainable PP-OCRv5 CTC recognition path; auxiliary NRTR head is unused."""
    def __init__(self,config,branch,rank=0,lr=1e-4):
        import paddle,yaml
        self.paddle=paddle;self.config=config;self.branch=branch;self.base_lr=lr
        self.device=config.get('paddle_device','gpu:0')
        if self.device.startswith('gpu') and not paddle.is_compiled_with_cuda():raise RuntimeError('Use the isolated Paddle GPU environment from the setup cell')
        paddle.set_device(self.device);paddle.seed(config['seed'])
        # Stable native parameter/optimizer names across processes and trials.
        self.name_guard=paddle.utils.unique_name.guard();self.name_guard.__enter__()
        repo=Path(config['paddle_repo']);sys.path.insert(0,str(repo))
        from ppocr.modeling.architectures import build_model
        # Load only recognition decoding; the package initializer also imports
        # unrelated detection postprocessors and their optional dependencies.
        import importlib.util
        spec=importlib.util.spec_from_file_location('native_rec_decoder',repo/'ppocr/postprocess/rec_postprocess.py')
        decoding=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoding)
        name=branch
        cfg=repo/('configs/rec/PP-OCRv5/PP-OCRv5_server_rec.yml' if name=='PP-OCRv5_server_rec' else 'configs/rec/PP-OCRv5/multi_language/latin_PP-OCRv5_mobile_rec.yml')
        settings=yaml.safe_load(cfg.read_text('utf-8'))
        # Use the exact published inference vocabulary for this branch, including Arabic.
        inf_path=Path(config.get('paddle_vocab',str(Path.home()/'.paddlex/official_models')))/(name+'.yml')
        if not inf_path.exists():inf_path=Path.home()/'.paddlex/official_models'/name/'inference.yml'
        inf=yaml.safe_load(inf_path.read_text('utf-8'))
        vocab=inf['PostProcess']['character_dict'];dictionary=Path(config['output'])/'assets'/f'{name}_dict.txt';dictionary.parent.mkdir(parents=True,exist_ok=True)
        dictionary.write_text('\n'.join(vocab)+'\n',encoding='utf-8')
        self.decoder=decoding.CTCLabelDecode(character_dict_path=str(dictionary),use_space_char=True);chars=len(self.decoder.character)
        settings['Architecture']['Head']['out_channels_list']={'CTCLabelDecode':chars,'NRTRLabelDecode':chars+3,'SARLabelDecode':chars+2}
        self.model=build_model(settings['Architecture'])
        weights_path=Path(config['paddle_weights'])/(name+'_pretrained.pdparams')
        assets=weights_path.parent.parent;manifest=read(assets/'download_manifest.json')
        weights_hash=sha(weights_path)
        if manifest.get(str(weights_path.resolve()),{}).get('sha256')!=weights_hash:raise ValueError('Native pretrained weight checksum differs from download manifest')
        if str(inf_path.resolve()) in manifest and manifest[str(inf_path.resolve())]['sha256']!=sha(inf_path):raise ValueError('Pretrained vocabulary changed')
        self.asset_signature=digest({'weights':weights_hash,'vocabulary':sha(inf_path),'config':sha(cfg),'source_archive':sha(assets/'paddle_source.zip')})
        weights=paddle.load(str(weights_path))
        expected=self.model.state_dict();bad=[k for k,v in expected.items() if k not in weights or list(weights[k].shape)!=list(v.shape)]
        if bad:raise ValueError('Native checkpoint/config mismatch: '+str(bad[:8]))
        self.model.set_state_dict({k:weights[k] for k in expected})
        # Recognition uses CTC; freeze unused auxiliary decoder and optimize deployed path.
        for n,p in self.model.named_parameters():
            if 'gtc_head' in n or 'before_gtc' in n:p.stop_gradient=True
        self.optimizer=paddle.optimizer.AdamW(learning_rate=lr,parameters=[p for p in self.model.parameters() if not p.stop_gradient],weight_decay=3e-5,grad_clip=paddle.nn.ClipGradByGlobalNorm(1.))
        self.char_to_id={c:i for i,c in enumerate(self.decoder.character)}
        self.optimizer.clear_grad()
    def supported(self,c):return PP_BRANCHES.get(CLASSES[c])==self.branch
    def tensor(self,image,min_steps=0):
        import cv2
        a=np.asarray(image.convert('RGB'))[:,:,::-1];w=max(32,int(math.ceil(48*image.width/max(1,image.height)/8)*8),min_steps*8)
        if w>4096:raise ValueError('PP crop exceeds width limit; inspect source crop')
        a=cv2.resize(a,(w,48)).transpose(2,0,1).astype('float32')/127.5-1
        return self.paddle.to_tensor(a[None])
    def train_step(self,image,text,scale):
        p=self.paddle;self.model.train()
        # MultiHead eval returns the CTC path; CTCHead remains train-mode (raw logits).
        self.model.head.training=False;self.model.head.ctc_head.train()
        target=self.decoder.pred_reverse(text) if self.decoder.reverse else text
        if self.decoder.reverse and self.decoder.pred_reverse(target)!=text:raise ValueError('Arabic logical/decoder order is not reversible for this label; review it')
        encoded=[self.char_to_id[c] for c in target]
        required=len(encoded)+sum(a==b for a,b in zip(encoded,encoded[1:]))
        x=self.tensor(image,min_steps=required)
        # PPLCNetV3 training pooling fixes output width at 40. For longer labels,
        # use its variable-width pooling while leaving child BN/dropout in train mode.
        if required > 40 and self.model.backbone.__class__.__name__ == 'PPLCNetV3':
            self.model.backbone.training=False
        logits=self.model(x)
        if logits.shape[1]<required:raise ValueError('CTC input too short for label; inspect crop')
        labels=p.to_tensor(np.array(encoded,np.int32)[None]);lengths=p.to_tensor([len(encoded)],dtype='int64')
        loss=p.nn.functional.ctc_loss(logits.transpose([1,0,2]),labels,p.to_tensor([logits.shape[1]],dtype='int64'),lengths,blank=0,reduction='mean')
        if not bool(p.isfinite(loss).item()):raise RuntimeError('Non-finite CTC loss')
        (loss/scale).backward();return float(loss.item())
    def step(self,fraction):
        multiplier=min(1.,max(.01,fraction/.05)) if fraction<.05 else .1+.9*(1+math.cos(math.pi*(fraction-.05)/.95))/2
        self.optimizer.set_lr(self.base_lr*multiplier);self.optimizer.step();self.optimizer.clear_grad()
    def infer(self,image,class_id):
        self.model.eval()
        with self.paddle.no_grad():return self.decoder(self.model(self.tensor(image)).numpy())[0][0]
    def save(self,path,state):
        p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
        # Paddle GeneratorState is not picklable on Windows. The training loop
        # deterministically reseeds each sample using its epoch and position.
        self.paddle.save({'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),'state':state,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'rng_mode':'per-sample deterministic Paddle seed'},str(t));t.replace(p)
    def load(self,path,optimizer=True):
        j=self.paddle.load(str(path));self.model.set_state_dict(j['model'])
        if optimizer:
            self.optimizer.set_state_dict(j['optimizer']);random.setstate(j['python_rng']);np.random.set_state(j['numpy_rng'])
        return j['state']
    def close(self):
        import gc
        self.model=None;self.optimizer=None;gc.collect()
        if self.device.startswith('gpu'):self.paddle.device.cuda.empty_cache()
        self.name_guard.__exit__(None,None,None)

"""Training, paired evaluation, and execution entry point (embedded in notebook)."""
def construct(config,engine,trial,branch=None):
    return PaddleOCRTrain(config,branch,lr=trial['lr']) if engine=='ppocrv5' else TorchOCR(config,engine,rank=trial['rank'],lr=trial['lr'])
def dev_score(model,rows,status_path=None):
    grouped=defaultdict(list)
    started=time.monotonic()
    for index,r in enumerate(rows,1):
        with Image.open(r['crop']) as im:text=model.infer(im.convert('RGB'),r['class_id'])
        grouped[r['class_id']].append(recognition_counts(r['text'],text))
        if status_path and (index%25==0 or index==len(rows)):
            state={'stage':'development','completed':index,'total':len(rows),'eta_seconds':(time.monotonic()-started)/index*(len(rows)-index)}
            write(status_path,state);print(json.dumps(state),flush=True)
    values=[metrics(g) for g in grouped.values()]
    return {'macro_accuracy':float(np.mean([v['Word_Accuracy'] for v in values])),
            'macro_cer':float(np.mean([v['CER'] for v in values])),'per_class':{CLASSES[k]:metrics(v) for k,v in grouped.items()}}
def score_key(score):return (score['macro_accuracy'],-score['macro_cer'])
def training_rows(data,model,folder):
    kept=[];excluded=[]
    for r in data['rows']:
        if not model.supported(r['class_id']):continue
        if hasattr(model,'char_to_id') and any(c not in model.char_to_id for c in r['text']):
            excluded.append({'id':r['id'],'split':r['split'],'text':r['text'],'reason':'Characters outside fixed pretrained vocabulary'})
            # Keep unsupported text in development scoring, never silently shorten labels.
            if r['split']=='train':continue
        kept.append(r)
    write(folder/'vocabulary_exclusions.json',excluded)
    return [r for r in kept if r['split']=='train'],[r for r in kept if r['split']=='development']
def gate(config,engine,branch=None):
    data=read(Path(config['output'])/'data.json');trial={'rank':16,'lr':1e-4 if engine=='ppocrv5' else 1e-5}
    folder=Path(config['output'])/engine/(branch or 'gate');folder.mkdir(parents=True,exist_ok=True)
    model=construct(config,engine,trial,branch);train,dev=training_rows(data,model,folder)
    if not train or not dev:raise ValueError('Empty training or development branch')
    r=train[0];im=Image.open(r['crop']).convert('RGB');before=model.infer(im,r['class_id'])
    model.save(folder/'gate_initial.pt',{'epoch':0});loss=model.train_step(im,r['text'],1)
    if hasattr(model,'torch'):
        gradients=[p.grad for p in model.parameters if p.grad is not None]
        if not gradients or not all(model.torch.isfinite(g).all() for g in gradients) or not any(g.abs().sum()>0 for g in gradients):raise RuntimeError('Missing/non-finite/zero gradients')
        peak=int(model.torch.cuda.max_memory_allocated())
    else:
        gradients=[p.grad for p in model.model.parameters() if p.grad is not None]
        if not gradients or not all(bool(model.paddle.isfinite(g).all().item()) for g in gradients):raise RuntimeError('Missing/non-finite gradients')
        peak=int(model.paddle.device.cuda.max_memory_allocated())
    model.step(.1);model.save(folder/'gate_updated.pt',{'epoch':0});updated=model.infer(im,r['class_id'])
    model.load(folder/'gate_initial.pt',optimizer=False);restored=model.infer(im,r['class_id'])
    if before!=restored:raise RuntimeError('Checkpoint reload changed deterministic prediction')
    model.load(folder/'gate_updated.pt')
    if updated!=model.infer(im,r['class_id']):raise RuntimeError('Updated checkpoint reload failed')
    result={'engine':engine,'branch':branch,'loss':loss,'peak_bytes':peak,'initial_text':before,'updated_text':updated,'reload_passed':True,'status':'passed'}
    write(folder/'gate.json',result);model.close();return result

def train_trial(config,engine,trial,folder,limit,branch=None):
    data=read(Path(config['output'])/'data.json');folder.mkdir(parents=True,exist_ok=True)
    model=construct(config,engine,trial,branch)
    import importlib.metadata
    packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    identity={'data':data['signature'],'engine':engine,'branch':branch,'trial':trial,'schedule':config,'assets':model.asset_signature,'packages':packages,'python':sys.version}
    if (folder/'identity.json').exists() and read(folder/'identity.json')!=identity:raise ValueError('Training settings changed; use another output run')
    write(folder/'identity.json',identity)
    train,dev=training_rows(data,model,folder)
    state={'epoch':0,'offset':0,'bad_epochs':0,'best':None,'history':[]};last=folder/'last.pt'
    if last.exists():state=model.load(last)
    try:
        counts=Counter(r['class_id'] for r in train);weights=np.array([1/math.sqrt(counts[r['class_id']]) for r in train]);weights/=weights.sum()
        while state['epoch']<limit and state['bad_epochs']<config['patience']:
            epoch=state['epoch'];rng=np.random.default_rng(config['seed']+epoch)
            order=rng.choice(len(train),len(train),replace=True,p=weights).tolist();offset=state['offset'];started=time.monotonic();seen=0
            accum=config['effective_batch'];losses=[]
            for start in range(offset,len(order),accum):
                chunk=order[start:start+accum]
                for position,index in enumerate(chunk,start):
                    r=train[index]
                    if hasattr(model,'paddle'):model.paddle.seed(config['seed']+epoch*len(order)+position)
                    with Image.open(r['crop']) as im:im=augment(im.convert('RGB'),random.Random(config['seed']+epoch*100000+position))
                    try:losses.append(model.train_step(im,r['text'],len(chunk)))
                    except Exception as error:
                        raise RuntimeError(f"Training sample {r['id']} failed in {engine}, branch={branch}, epoch={epoch+1}, position={position}, crop={r['crop']}: {error}") from error
                model.step((epoch+(start+len(chunk))/len(order))/config['max_epochs'])
                state['offset']=start+len(chunk);seen+=len(chunk)
                if (start//accum)%config['checkpoint_every_steps']==0 or state['offset']==len(order):model.save(last,state)
                progress={'stage':'training','engine':engine,'branch':branch,'trial':trial,'epoch':epoch+1,'max_epochs':config['max_epochs'],'samples':state['offset'],'samples_in_epoch':len(order),
                          'epoch_eta_seconds':(time.monotonic()-started)/max(1,seen)*(len(order)-state['offset']),'loss':float(np.mean(losses[-accum:]))}
                write(folder/'status.json',progress)
                if (start//accum)%10==0:print(json.dumps(progress),flush=True)
            print(f'{engine}: development evaluation after epoch {epoch+1}',flush=True)
            score=dev_score(model,dev,folder/'status.json');improved=state['best'] is None or score_key(score)>score_key(state['best'])
            state['bad_epochs']=0 if improved else state['bad_epochs']+1;state['epoch']=epoch+1;state['offset']=0
            entry={'epoch':epoch+1,'macro_accuracy':score['macro_accuracy'],'macro_cer':score['macro_cer'],'improved':improved,'bad_epochs':state['bad_epochs'],'seconds':time.monotonic()-started}
            state['history'].append(entry)
            if improved:state['best']=score;model.save(folder/'best.pt',state)
            model.save(last,state);write(folder/'history.json',state['history']);print(entry,flush=True)
        write(folder/'status.json',{'stage':'trial_complete','epochs':state['epoch'],'best':state['best'],'early_stopped':state['bad_epochs']>=config['patience']})
        return state['best']
    finally:model.close()

def train_engine(config,engine):
    root=Path(config['output'])/engine;root.mkdir(parents=True,exist_ok=True)
    if (root/'training_complete.json').exists():print('Reusing completed training:',engine);return
    branches=list(dict.fromkeys(PP_BRANCHES.values())) if engine=='ppocrv5' else [None];selected={}
    for branch in branches:
        base=root/(branch or 'trials');g=base/'gate.json' if branch else root/'gate/gate.json'
        if not g.exists():gate(config,engine,branch)
        trials=[{'lr':lr,'rank':0} for lr in [1e-4,5e-4]] if engine=='ppocrv5' else [{'lr':lr,'rank':rank} for lr in [1e-5,5e-5] for rank in [16,32]]
        choice=base/'search_selection.json'
        if choice.exists():
            selected_trial=read(choice);i=selected_trial['index'];trial=trials[i];folder=base/f'trial_{i+1}'
        else:
            scores=[]
            for i,trial in enumerate(trials):
                folder=base/f'trial_{i+1}';score=train_trial(config,engine,trial,folder,config['search_epochs'],branch);scores.append((score_key(score),i,trial,folder))
            _,i,trial,folder=max(scores,key=lambda x:(x[0],-x[1]))
            write(choice,{'index':i,'trial':trial,'search_epochs':config['search_epochs']})
        best=train_trial(config,engine,trial,folder,config['max_epochs'],branch)
        selected[branch or engine]={'trial':trial,'checkpoint':str(folder/'best.pt'),'checkpoint_hash':sha(folder/'best.pt'),'score':best,'assets':read(folder/'identity.json')['assets']}
    write(root/'training_complete.json',{'selected':selected,'data_signature':read(Path(config['output'])/'data.json')['signature']})

def evaluate_engine(config,engine):
    data=read(Path(config['output'])/'data.json');root=Path(config['output'])/engine;done=read(root/'training_complete.json')
    if done['data_signature']!=data['signature']:raise ValueError('Training split changed')
    saved=predictions_for(config,data['validation']);rows=[];total=0;started=time.monotonic()
    branches=list(dict.fromkeys(PP_BRANCHES.values())) if engine=='ppocrv5' else [None]
    # Materialize inference tasks first. GT text never enters the inference task structure.
    tasks=[];records={r['id']:r for r in data['validation']}
    for r in data['validation']:
        image=Image.open(r['image']).convert('RGB');votes,groups=geometry(r,saved,config['confidence'])
        folder=root/'images'/Path(r['original_name']).stem;folder.mkdir(parents=True,exist_ok=True)
        Image.open(r['image']).save(folder/'original.png');np.save(folder/'votes.npy',votes)
        for k in range(5):
            consensus='Original' if k==0 else f'C{k}'
            masked=image if k==0 else Image.fromarray(np.where((votes>=k)[:,:,None],np.asarray(image),255).astype(np.uint8))
            if k:Image.fromarray((votes>=k).astype(np.uint8)*255).save(folder/f'{consensus}_mask.png');masked.save(folder/f'{consensus}_OCR_input.png')
            for g in r['gt']:
                p=folder/f'{consensus}_GT_{g["gt_index"]}.png';crop_quad(grayscale(masked),g['polygon']).save(p)
                tasks.append({'image_id':r['id'],'view':'GT' if k==0 else 'GT_masked','consensus':consensus,'index':g['gt_index'],'class_id':g['class_id'],'crop':str(p),'polygon':g['polygon']})
            if k:
                for j,g in enumerate(groups):
                    a=g['xyxy'];x1,y1=np.floor(a[:2]).astype(int);x2,y2=np.ceil(a[2:]).astype(int)
                    if not np.any(votes[y1:y2,x1:x2]>=k):continue
                    p=folder/f'{consensus}_prediction_{j}.png';grayscale(masked.crop((x1,y1,x2,y2))).save(p)
                    tasks.append({'image_id':r['id'],'view':'Pipeline','consensus':consensus,'index':j,'class_id':g['class_id'],'crop':str(p),'polygon':rect_polygon([x1,y1,x2,y2])})
    results={};times=[];cached=0
    expected=2*sum(engine!='ppocrv5' or CLASSES[t['class_id']] in PP_BRANCHES for t in tasks)
    for version in ['pretrained','fine_tuned']:
        for branch in branches:
            selected=done['selected'][branch or engine];checkpoint=Path(selected['checkpoint'])
            if sha(checkpoint)!=selected['checkpoint_hash']:raise ValueError('Checkpoint changed')
            model=construct(config,engine,selected['trial'],branch)
            if model.asset_signature!=selected['assets']:raise ValueError('Pretrained model assets changed after training')
            if version=='fine_tuned':model.load(checkpoint,optimizer=False)
            try:
                for task in tasks:
                    if not model.supported(task['class_id']):continue
                    key=digest({'task':task,'crop':sha(task['crop']),'data':data['signature'],'version':version,'weights':selected['checkpoint_hash'] if version=='fine_tuned' else 'pretrained','branch':branch})
                    cache=root/'evaluation_cache'/f'{key}.json'
                    if cache.exists():
                        p=read(cache)
                        if p['hash']!=digest(p['prediction']):raise ValueError('Corrupt prediction cache')
                        raw=p['prediction']['text'];cached+=1
                    else:
                        t=time.monotonic();raw=model.infer(Image.open(task['crop']).convert('RGB'),task['class_id']);times.append(time.monotonic()-t);p={'text':raw};write(cache,{'prediction':p,'hash':digest(p)})
                    results[(version,task['image_id'],task['view'],task['consensus'],task['index'])]=raw;total+=1
                    if total%25==0 or total==expected:
                        progress={'stage':'validation','engine':engine,'version':version,'completed':total,'total':expected,'cached':cached,
                                  'eta_seconds_if_remaining_uncached':float(np.mean(times)*(expected-total)) if times else None}
                        write(root/'evaluation_status/status.json',progress);print(json.dumps(progress),flush=True)
            finally:model.close()
    for version in ['pretrained','fine_tuned']:
        for r in data['validation']:
            textlines=[r['original_name']+' - '+version,'Ground truth | OCR prediction','']
            def field(s):return '\u2068'+str(s).replace('\r','').replace('\n','\\n')+'\u2069'
            for k in range(5):
                consensus='Original' if k==0 else f'C{k}';view='GT' if k==0 else 'GT_masked'
                for g in r['gt']:
                    raw=results.get((version,r['id'],view,consensus,g['gt_index']),'')
                    row={'Model':engine,'Version':version,'View':view,'Consensus':consensus,'Image_Name':r['original_name'],'Class':CLASSES[g['class_id']],
                         'GT_Text':g['raw_text'],'OCR_Text':raw,'GT_Index':g['gt_index'],'Supported':not(engine=='ppocrv5' and g['class_id']==1),**recognition_counts(g['raw_text'],raw)}
                    rows.append(row);textlines.append(consensus+' | '+field(g['raw_text'])+' | '+field(raw or '[empty / unsupported]'))
                if k:
                    pred=[]
                    for task in tasks:
                        if task['image_id']!=r['id'] or task['view']!='Pipeline' or task['consensus']!=consensus:continue
                        raw=results.get((version,r['id'],'Pipeline',consensus,task['index']),'')
                        if norm(raw):pred.append({'text':raw,'class_id':task['class_id'],'polygon':task['polygon']})
                    scored,ignored=pipeline_score(r,pred)
                    rows.extend([{'Model':engine,'Version':version,'View':'Pipeline','Consensus':consensus,'Image_Name':r['original_name'],**x} for x in scored])
                    folder=root/'images'/Path(r['original_name']).stem
                    write(folder/f'{version}_{consensus}_predictions.json',{'predictions':pred,'scores':scored,'ignored_prediction_indices':ignored})
                    from PIL import ImageDraw
                    overlay=Image.open(r['image']).convert('RGB');draw=ImageDraw.Draw(overlay)
                    for j,p in enumerate(pred):
                        poly=list(map(tuple,np.array(p['polygon']).reshape(-1,2)));draw.line(poly+[poly[0]],fill='orange',width=2);draw.text(poly[0],str(j),fill='red')
                    overlay.save(folder/f'{version}_{consensus}_OCR_regions.png')
                    errors=Image.open(r['image']).convert('RGB');draw=ImageDraw.Draw(errors)
                    prediction_rows={x['Prediction_Index']:x for x in scored if 'GT_Index' not in x}
                    for j,p in enumerate(pred):
                        poly=list(map(tuple,np.array(p['polygon']).reshape(-1,2)));colour='red' if prediction_rows.get(j,{}).get('FP',0) else 'lime'
                        draw.line(poly+[poly[0]],fill=colour,width=3);draw.text(poly[0],str(j),fill=colour)
                    for x in scored:
                        if x.get('FN'):
                            g=next(g for g in r['gt'] if g['gt_index']==x['GT_Index']);poly=list(map(tuple,np.array(g['polygon']).reshape(-1,2)));draw.line(poly+[poly[0]],fill='blue',width=2)
                    errors.save(folder/f'{version}_{consensus}_errors.png')
                    textlines.extend(['','Pipeline '+consensus+' (region numbers match the overlay):'])
                    textlines.extend([str(x.get('GT_Index','extra'))+' | '+field(x.get('GT_Text',''))+' | '+field(x.get('OCR_Text','') or '[empty]')+' | '+x['Result'] for x in scored])
            (root/'images'/Path(r['original_name']).stem/f'{version}_TEXT_COMPARISON.txt').write_text('\n'.join(textlines),encoding='utf-8')
    for r in data['validation']:
        folder=root/'images'/Path(r['original_name']).stem
        text='\n\n'.join((folder/f'{v}_TEXT_COMPARISON.txt').read_text('utf-8') for v in ['pretrained','fine_tuned'])
        (folder/'TEXT_COMPARISON.txt').write_text(text,encoding='utf-8')
        (folder/'README.txt').write_text('Original: source validation image. C1-C4 masks: pixels kept by at least 1-4 YOLO models. OCR_input images keep original colours inside the mask and white outside. Recognition crops are converted to grayscale before OCR. GT crops use annotated regions and scripts; prediction crops use saved YOLO boxes and predicted scripts. OCR_regions shows proposal numbers; look up their text in the JSON and TEXT_COMPARISON.txt. Error outlines: green = correct text and location, red = extra or wrong text, blue = missed or wrong annotated text. Wrong text counts as both an extra prediction and a missed annotation. TEXT_COMPARISON.txt contains both versions with ground truth and OCR side by side.',encoding='utf-8')
    write(root/'evaluation.json',{'rows':rows,'data_signature':data['signature'],'training':done})
    report(config)

def self_tests():
    assert recognition_counts('cat','cat')['Correct']==1
    assert recognition_counts('a b','a c d')['Word_Errors']==2
    assert recognition_counts('abc','')['Character_Errors']==3
    assert recognition_counts('a','abcdef')['Character_Errors']==5
    assert norm(' e\u0301  a ')== '\u00e9 a'
    assert norm('\u0627\u0644\u0633\u0644\u0627\u0645')=='\u0627\u0644\u0633\u0644\u0627\u0645'
    r={'width':20,'height':20,'gt':[{'polygon':rect_polygon([1,1,8,8]),'raw_text':'cat','gt_index':0,'class_id':5}],'ignored':[]}
    p={'polygon':rect_polygon([1,1,8,8]),'text':'cat','class_id':5}
    m=metrics(pipeline_score(r,[p,p])[0]);assert (m['TP'],m['FP'],m['FN'])==(1,1,0)
    m=metrics(pipeline_score(r,[{**p,'text':'dog'}])[0]);assert (m['TP'],m['FP'],m['FN'])==(0,1,1)
    m=metrics(pipeline_score(r,[])[0]);assert m['CER']==1 and m['WER']==1
    assert len(matching(np.ones((2,2)),np.ones((2,2),bool)))==2
    r['ignored']=[{'polygon':rect_polygon([10,10,18,18]),'source_polygon_line':9}]
    extra={**p,'polygon':rect_polygon([10,10,18,18])}
    scored,ignored=pipeline_score(r,[p,extra]);assert metrics(scored)['FP']==0 and ignored==[1]
    record={'id':'test','width':12,'height':10}
    box={'confidence':.9,'xyxy':[1.2,2.2,7.1,8.1],'class_id':0}
    saved={name:{'test':[box,box]} for name in ['v8','v9','v10','v11']}
    votes,proposals=geometry(record,saved);assert votes.max()==4 and len(proposals)==1
    v2,p2=geometry({**record,'gt':[{'raw_text':'changed GT','class_id':6}]},saved)
    assert np.array_equal(votes,v2) and proposals==p2,'Ground truth entered inference geometry'
    x=np.array([0,1,2,3,4]);assert all(np.all((x>=k+1)<=(x>=k)) for k in range(1,4))
    print('Metric, Unicode, duplicate, empty-output, assignment and consensus checks passed.')

def worker_main():
    import argparse,traceback
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--action',choices=['prepare','gate','train','evaluate','report','test'],required=True);parser.add_argument('--engine',choices=ENGINES)
    args=parser.parse_args();config=read(args.config);os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    root=Path(config['output']);lock=root/f'{args.engine or args.action}.lock';root.mkdir(parents=True,exist_ok=True)
    # OS lock releases after a crash; no stale PID-file lockout on Windows.
    handle=lock.open('a+b');handle.write(b'0');handle.flush();handle.seek(0)
    import msvcrt
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('Another process is already running this engine')
    try:
        if args.action=='prepare':prepare(config)
        elif args.action=='test':self_tests()
        elif args.action=='report':report(config)
        elif args.action=='gate':
            for branch in list(dict.fromkeys(PP_BRANCHES.values())) if args.engine=='ppocrv5' else [None]:print(gate(config,args.engine,branch))
        elif args.action=='train':train_engine(config,args.engine)
        elif args.action=='evaluate':evaluate_engine(config,args.engine)
    except BaseException:
        write(root/f'{args.engine or args.action}_failure.json',{'action':args.action,'error':traceback.format_exc()});raise
    finally:handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1);handle.close()

if __name__ == "__main__": worker_main()
