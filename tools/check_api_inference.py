"""Actual in-process HTTP upload plus isolated GPU workers, on a synthetic image."""
from pathlib import Path
import io, json, os, secrets, sys, time, zipfile, shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from PIL import Image,ImageDraw
from fastapi.testclient import TestClient
from backend import main
from backend.common import write

def main_check():
    # The API process uses installed source workers; all weights come from the bundle.
    workers=json.loads((ROOT/'verification/local_interpreters.json').read_text())
    main.CONFIG={**main.CONFIG,'detector_python':workers['qwen25'],'ocr_pythons':workers}
    main.JOBS=ROOT/'runtime/api_smoke_jobs'
    main.JOBS.mkdir(parents=True,exist_ok=True)
    os.environ['SCENE_TEXT_API_TOKEN']=secrets.token_urlsafe(32) # Never written or logged.
    image=Image.new('RGB',(640,200),'white');draw=ImageDraw.Draw(image)
    draw.text((35,65),'RESEARCH OCR TEST 123',font_size=32,fill='black')
    data=io.BytesIO();image.save(data,format='PNG');started=time.time()
    with TestClient(main.app) as client:
        headers={'Authorization':'Bearer '+os.environ['SCENE_TEXT_API_TOKEN'],'Content-Type':'application/octet-stream'}
        response=client.post('/api/jobs?engine=qwen25&version=fine_tuned',content=data.getvalue(),headers=headers)
        response.raise_for_status();id=response.json()['id'];last=None
        while time.time()-started<600:
            response=client.get('/api/jobs/'+id,headers=headers);response.raise_for_status();status=response.json()
            now=(status['status'],status.get('progress',{}).get('message'))
            if now!=last:print(now,flush=True);last=now
            if status['status'] in ['completed','failed','interrupted']:break
            time.sleep(1)
        if status['status']!='completed':raise RuntimeError(str(status))
        result=status['result'];summary=result['summary']
        assert sum(summary['exact_vote_counts'])==640*200
        counts=[summary['consensus_pixels'][f'C{k}'] for k in range(1,5)]
        assert counts==sorted(counts,reverse=True)
        assert list(result['recognition'])==['C1','C2','C3','C4']
        download=client.get(f'/api/jobs/{id}/files/results.zip',headers=headers);download.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            assert archive.testzip() is None
            assert 'config.json' not in archive.namelist()
        example=ROOT/'examples/synthetic_result';example.mkdir(parents=True,exist_ok=True)
        for f in (main.JOBS/id).iterdir():
            if main.output_file(f):shutil.copyfile(f,example/f.name)
        write(ROOT/'verification/api_inference.json',{'status':'passed','engine':'qwen25','version':'fine_tuned',
            'real_http_controller_and_gpu_workers':True,'models_loaded_from':str(ROOT/'models'),
            'sample':'Synthetic 640x200 original-colour text image; not a dataset accuracy evaluation',
            'consensus_pixels':summary['consensus_pixels'],'recognized_regions':{k:len(v) for k,v in result['recognition'].items()},
            'elapsed_seconds':time.time()-started,'download_zip_integrity':'passed','private_config_in_zip':False})
    print('Actual API upload, four detectors, C1-C4, Qwen recognition and result download passed.',flush=True)

if __name__=='__main__':main_check()
