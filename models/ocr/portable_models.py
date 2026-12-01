"""Load the exported ICDAR models from any extraction directory.

Requires the corresponding source-compatible framework environment. Does not train.
"""
from pathlib import Path
import hashlib
import json
import os

IDS={'paddle_vl15':'PaddlePaddle/PaddleOCR-VL-1.5', 'paddle_vl16':'PaddlePaddle/PaddleOCR-VL-1.6', 'qwen25':'Qwen/Qwen2.5-VL-3B-Instruct', 'surya':'surya'}
CLASSES=['Arabic','Bangla','Chinese','Japanese','Korean','Latin','Symbols']


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def verify_bundle(root):
    root=Path(root).resolve();manifest=read(root/'PACKAGE_MANIFEST.json')
    for i,(name,info) in enumerate(manifest['files'].items(),1):
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Unsafe manifest path')
        if not path.is_file() or path.stat().st_size!=info['bytes'] or sha(path)!=info['sha256']:
            raise ValueError('Missing or changed transferred file: '+name)
        if i%250==0:print('Verified',i,'files',flush=True)
    print('All',len(manifest['files']),'transferred files verified.',flush=True)


def worker_namespace(root):
    root=Path(root).resolve()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    manifest=read(root/'provenance/original_base_manifest.json')
    runtime=root/'runtime';experiment=runtime/'experiment'
    target=experiment/'OCR_Consensus_Results/ocr_candidate_models/manifest.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    # Preserve historical manifest identity for selected-checkpoint compatibility.
    # model_path below resolves those exact file hashes under the extracted bundle.
    target.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    assets=root/'paddle_assets';download=read(assets/'download_manifest.json');relocated=dict(download)
    for original,value in download.items():
        normalized=original.replace('\\','/')
        marker='/ocr_finetune_assets/'
        if marker in normalized:
            local=assets/normalized.split(marker,1)[1]
            if local.exists():relocated[str(local.resolve())]=value
    # Keep the original manifest immutable and use a runtime copy of the tiny metadata.
    # Paddle's adapter expects the manifest beside paddle_weights; replace only that read.
    (runtime/'paddle_download_manifest.json').write_text(json.dumps(relocated,indent=2),encoding='utf-8')
    source=(root/'reference_code/embedded_ocr_worker.py').read_text('utf-8')
    old="manifest=read(assets/'download_manifest.json')"
    if source.count(old)!=1:raise RuntimeError('Unsupported PP-OCR adapter source')
    source=source.replace(old,"manifest=read(Path(config['portable_runtime'])/'paddle_download_manifest.json')")
    ns={'__name__':'portable_ocr_worker'}
    exec(compile(source,str(root/'reference_code/embedded_ocr_worker.py'),'exec'),ns)
    def local_model_path(config,engine):
        entry=manifest[IDS[engine]];directory=root/'ocr_base'/engine
        for name,expected in entry['files'].items():
            if sha(directory/name)!=expected:raise ValueError('Base model changed: '+name)
        return str(directory)
    ns['model_path']=local_model_path
    config=read(root/'provenance/inference_settings.json')
    config.update(project=str(root),experiment=str(experiment),output=str(runtime/'inference'),
                  portable_runtime=str(runtime),paddle_repo=str(assets/'PaddleOCR'),
                  paddle_weights=str(assets/'paddle_weights'),paddle_vocab=str(assets/'vocab'),
                  paddle_device=os.environ.get('SCENE_TEXT_PADDLE_DEVICE','gpu:0'))
    return ns,config


def load_ocr(root,engine,version='fine_tuned',class_id=5):
    root=Path(root).resolve()
    if engine not in ['ppocrv5',*IDS]:raise ValueError('Unknown OCR model')
    if version not in ['pretrained','fine_tuned']:raise ValueError('Unknown version')
    if class_id not in range(7):raise ValueError('Class ID must use the documented script mapping')
    ns,config=worker_namespace(root)
    branch=ns['PP_BRANCHES'].get(CLASSES[class_id]) if engine=='ppocrv5' else None
    if engine=='ppocrv5' and branch is None:raise ValueError('PP-OCRv5 has no Bangla reader in this experiment; record unsupported coverage')
    selected=read(root/'provenance'/engine/'training_complete.json')['selected'][branch or engine]
    checkpoint=root/'ocr_finetuned'/engine/(branch or engine)/'best.pt'
    if sha(checkpoint)!=selected['checkpoint_hash']:raise ValueError('Fine-tuned checkpoint changed')
    model=ns['construct'](config,engine,selected['trial'],branch)
    try:
        if model.asset_signature!=selected['assets']:raise ValueError('Base weights/config/vocabulary differ from training')
        # Validate every saved adapter tensor against the instantiated exact base.
        if engine != 'ppocrv5':
            payload=model.torch.load(checkpoint,map_location='cpu',weights_only=False)
            expected={n:tuple(p.shape) for n,p in model.model.named_parameters() if p.requires_grad}
            actual={n:tuple(p.shape) for n,p in payload['adapter'].items()}
            if payload['rank'] != model.rank or payload['targets'] != model.targets:
                raise ValueError('Adapter rank/target modules differ from exact base')
            if expected != actual:raise ValueError('Adapter keys/shapes differ from exact base')
            model.portable_validation={'kind':'custom_LoRA','rank':model.rank,'target_modules':model.targets,'adapter_shapes':actual,'all_keys_and_shapes_match':True}
        else:
            payload=model.paddle.load(str(checkpoint))
            expected={n:tuple(p.shape) for n,p in model.model.state_dict().items()}
            actual={n:tuple(p.shape) for n,p in payload['model'].items()}
            if expected != actual:raise ValueError('Native fine-tuned state keys/shapes differ from exact base architecture')
            model.portable_validation={'kind':'native_Paddle','branch':branch,'tensor_count':len(expected),'all_keys_and_shapes_match':True}
        del payload
        if version=='fine_tuned':model.load(checkpoint,optimizer=False)
        return model
    except BaseException:
        model.close();raise

