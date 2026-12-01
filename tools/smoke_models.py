"""Sequential offline OCR load/inference checks in the configured worker groups."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.common import configuration,read,write

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--interpreters',type=Path)
    a=ap.parse_args();cfg=configuration()
    interpreters=read(a.interpreters) if a.interpreters else cfg['ocr_pythons']
    out=ROOT/'verification/current_ocr';out.mkdir(exist_ok=True)
    results=[];started=time.time()
    for engine in ['ppocrv5','paddle_vl15','paddle_vl16','qwen25','surya']:
        for class_id in ([0,2,4,5] if engine=='ppocrv5' else [5]):
            for version in ['pretrained','fine_tuned']:
                key=f'{engine}_{class_id}_{version}';dest=out/(key+'.json')
                print('Checking',key,flush=True)
                command=[interpreters[engine],'-B','-u',str(ROOT/'models/ocr/verify_crop.py'),
                         '--root',str(ROOT/'models/ocr'),'--engine',engine,'--version',version,
                         '--class-id',str(class_id),'--result',str(dest)]
                try:
                    with (out/(key+'.log')).open('w',encoding='utf-8') as log:
                        process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=600,
                            env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1'})
                    row=read(dest) if dest.exists() else {'status':'failed','error':'No result JSON; inspect log'}
                    if process.returncode:row['status']='failed'
                    results.append({'key':key,'status':row['status'],'result':str(dest.relative_to(ROOT)),
                                    'prediction':row.get('prediction'),'error':row.get('error')})
                except Exception as exc:results.append({'key':key,'status':'failed','error':str(exc)})
                print(results[-1]['status'],key,flush=True)
                write(ROOT/'verification/current_ocr_summary.json',{'results':results,
                    'elapsed_seconds':time.time()-started,'complete':False})
    write(ROOT/'verification/current_ocr_summary.json',{'results':results,
        'elapsed_seconds':time.time()-started,'complete':True,
        'all_passed':all(x['status']=='passed' for x in results),
        'scope':'Actual offline loads and one synthetic crop per exact model/reader and version, from this bundle. Not an accuracy evaluation.'})
    return 0 if all(x['status']=='passed' for x in results) else 1

if __name__=='__main__':sys.exit(main())
