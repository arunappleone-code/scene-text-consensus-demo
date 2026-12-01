"""Run with each configured interpreter. Does not install or change packages."""
import argparse, importlib.metadata, json, platform, sys
p=argparse.ArgumentParser();p.add_argument('--framework',choices=['api','torch','paddle','surya'],required=True)
a=p.parse_args();r={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'group':a.framework}
if a.framework=='paddle':
    import paddle
    r.update(version=paddle.__version__,compiled_cuda=paddle.is_compiled_with_cuda(),cuda=str(paddle.version.cuda()))
    if not paddle.is_compiled_with_cuda():raise RuntimeError('GPU Paddle is required')
elif a.framework in ['torch','surya']:
    import torch
    r.update(version=torch.__version__,cuda=torch.version.cuda,gpu_available=torch.cuda.is_available())
    if not torch.cuda.is_available():raise RuntimeError('GPU PyTorch is required')
    r['gpu']=torch.cuda.get_device_name(0)
    if a.framework=='surya':r['surya_version']=importlib.metadata.version('surya-ocr')
else:
    import fastapi,uvicorn,PIL
    r.update(fastapi=fastapi.__version__,uvicorn=uvicorn.__version__,pillow=PIL.__version__)
print(json.dumps(r,indent=2))
