"""Regression checks for actual raster geometry, cache recovery and API boundaries."""
from pathlib import Path
import importlib.util, io, json, os, sys, tempfile, time, types, unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from PIL import Image

class PipelineTests(unittest.TestCase):
    def test_binary_model_vote_and_nested_consensus(self):
        import numpy as np
        # Execute preserved definitions without entering its CLI or loading a model.
        ns={'__name__':'geometry_regression'}
        exec((ROOT/'models/ocr/reference_code/embedded_ocr_worker.py').read_text('utf-8'),ns)
        box=lambda a:{'xyxy':a,'confidence':.9,'class_id':5}
        saved={'a':{'x':[box([0,0,3,3]),box([1,1,4,4])]},
               'b':{'x':[box([1,1,3,3])]},'c':{'x':[box([2,2,3,3])]},'d':{'x':[box([2,2,3,3])]}}
        votes,groups=ns['geometry']({'id':'x','width':5,'height':5},saved)
        self.assertEqual(int(votes[2,2]),4)
        self.assertEqual(int(votes[1,1]),2) # Two boxes from model a still one vote.
        self.assertEqual(int(votes[4,4]),0)
        self.assertEqual(int(np.bincount(votes.ravel(),minlength=5).sum()),25)
        for k in range(1,4):self.assertTrue(np.all((votes>=k+1)<=(votes>=k)))
        self.assertTrue(all(g['class_id']==5 for g in groups))

    def test_recognition_resume_reuses_finished_crop(self):
        from backend.worker import run
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);Image.new('RGB',(20,10),'white').save(job/'original.png')
            tasks=[]
            for i in range(2):
                Image.new('RGB',(10,10),'white').save(job/f'crop{i}.png')
                tasks.append({'consensus':'C1','index':i,'class_id':5,'xyxy':[i*10,0,(i+1)*10,10],'crop':f'crop{i}.png'})
            (job/'tasks.json').write_text(json.dumps(tasks));(job/'summary.json').write_text('{}')
            calls=[];attempt=[0]
            class Model:
                def infer(self,image,class_id):
                    calls.append(1)
                    if len(calls)==2 and attempt[0]==0:raise RuntimeError('simulated interrupted crop')
                    return 'OCR text'
                def close(self):pass
            fake=types.ModuleType('portable_models');fake.CLASSES=['Arabic','Bangla','Chinese','Japanese','Korean','Latin','Symbols']
            fake.worker_namespace=lambda root:({'norm':lambda s:' '.join(s.split())},{})
            fake.load_ocr=lambda *a:Model()
            old=sys.modules.get('portable_models');sys.modules['portable_models']=fake
            cfg={'ocr_root':str(job),'engine':'qwen25','version':'fine_tuned','input_fingerprint':'same'}
            try:
                with self.assertRaisesRegex(RuntimeError,'interrupted'):run(job,cfg,'recognize')
                self.assertTrue((job/'recognition_cache/C1_0.json').is_file())
                attempt[0]=1;run(job,cfg,'recognize')
                self.assertEqual(len(calls),3) # Crop zero was not recognized a second time.
                self.assertTrue((job/'recognize.complete.json').is_file())
                self.assertEqual(len(json.loads((job/'recognition.json').read_text())['C1']),2)
                import zipfile
                with zipfile.ZipFile(job/'results.zip') as z:
                    self.assertNotIn('config.json',z.namelist())
            finally:
                if old is None:sys.modules.pop('portable_models',None)
                else:sys.modules['portable_models']=old

class ApiTests(unittest.TestCase):
    def test_auth_upload_status_and_private_artifacts(self):
        from fastapi.testclient import TestClient
        from backend import main
        from backend.common import write
        with tempfile.TemporaryDirectory() as temp:
            old=main.JOBS,main.CONFIG,main.process_job
            main.JOBS=Path(temp);main.CONFIG={**main.CONFIG,'minimum_free_bytes':0}
            main.CONFIG['detector_python']=sys.executable
            main.CONFIG['ocr_pythons']={k:sys.executable for k in main.ENGINES}
            # This isolated HTTP check stubs GPU work only. Model load tests are separate.
            original_validate=main.validate_runtime;main.validate_runtime=lambda *args:None
            def fake_process(job):
                write(job/'result.json',{'test_only':True});main.state(job,status='completed')
                (job/'public.txt').write_text('output');(job/'worker.log').write_text('private')
            main.process_job=fake_process
            try:
                with TestClient(main.app) as client:
                    self.assertEqual(client.get('/api/models').status_code,401)
                    headers={'Authorization':'Bearer '+main.TOKEN,'Content-Type':'application/octet-stream'}
                    self.assertEqual(client.get('/api/models',headers=headers).status_code,200)
                    self.assertEqual(client.post('/api/jobs',content=b'not an image',headers=headers).status_code,400)
                    image=io.BytesIO();Image.new('RGB',(10,10)).save(image,format='PNG')
                    response=client.post('/api/jobs',content=image.getvalue(),headers=headers)
                    self.assertEqual(response.status_code,202);id=response.json()['id']
                    for _ in range(100):
                        status=client.get('/api/jobs/'+id,headers=headers).json()
                        if status['status']=='completed':break
                        time.sleep(.01)
                    self.assertEqual(status['status'],'completed')
                    self.assertEqual(client.get(f'/api/jobs/{id}/files/public.txt',headers=headers).status_code,200)
                    self.assertEqual(client.get(f'/api/jobs/{id}/files/config.json',headers=headers).status_code,404)
                    self.assertEqual(client.get(f'/api/jobs/{id}/files/worker.log',headers=headers).status_code,404)
                    self.assertEqual(client.get('/api/jobs/not-a-valid-id',headers=headers).status_code,404)
                    self.assertEqual(client.post(f'/api/jobs/{id}/resume',headers=headers).json()['status'],'completed')
            finally:
                main.JOBS,main.CONFIG,main.process_job=old;main.validate_runtime=original_validate

if __name__=='__main__':unittest.main()
