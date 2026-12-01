"""One offline load/inference check, run in the corresponding model environment."""
import argparse, json, os, sys, time, traceback, socket, importlib.metadata, platform
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--engine',required=True)
    p.add_argument('--class-id',type=int,default=5);p.add_argument('--version',required=True);p.add_argument('--result',required=True)
    a=p.parse_args();root=Path(a.root).resolve();started=time.time()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1')
    denied=[]
    def block(*args,**kwargs):
        denied.append(str(args[1:]));raise RuntimeError('Network disabled for portable verification')
    socket.socket.connect=block;socket.socket.connect_ex=block;socket.create_connection=block
    result={'engine':a.engine,'version':a.version,'class_id':a.class_id,'extraction_root':str(root),
            'offline':'HF/Transformers offline flags plus blocked Python socket connections',
            'python':sys.version,'platform':platform.platform(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']},
            'synthetic_input':'Original-colour RGB 320x64, white background, black text OCR TEST 123; no dataset images'}
    model=None
    try:
        from PIL import Image, ImageDraw, ImageFont
        sys.path.insert(0,str(root))
        import portable_models
        image=Image.new('RGB',(320,64),'white');draw=ImageDraw.Draw(image)
        fontpath=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/arial.ttf'
        font=ImageFont.truetype(str(fontpath),28) if fontpath.exists() else ImageFont.load_default()
        draw.text((10,12),'OCR TEST 123',font=font,fill='black')
        model=portable_models.load_ocr(root,a.engine,a.version,a.class_id)
        result['adapter_validation']=model.portable_validation
        if a.engine=='ppocrv5':
            result['framework']={'paddle':model.paddle.__version__,'cuda':str(model.paddle.version.cuda()),'device':model.paddle.get_device()}
        else:
            result['framework']={'torch':model.torch.__version__,'cuda':model.torch.version.cuda,'device':model.torch.cuda.get_device_name(0)}
        result['prediction']=model.infer(image,a.class_id)
        if not isinstance(result['prediction'],str):raise TypeError('Inference did not return text')
        result['status']='passed';result['meaning']='Load, adapter structure and one crop inference passed; not an accuracy benchmark.'
    except BaseException:
        result['status']='failed';result['error']=traceback.format_exc()
    finally:
        if model is not None:
            try:model.close()
            except BaseException:result['cleanup_error']=traceback.format_exc()
        result['network_attempts']=denied;result['elapsed_seconds']=time.time()-started
        dest=Path(a.result);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['packages']},ensure_ascii=True),flush=True)
    return 0 if result['status']=='passed' else 1

if __name__=='__main__':sys.exit(main())
