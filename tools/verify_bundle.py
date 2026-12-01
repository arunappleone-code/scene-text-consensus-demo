"""Verify backend assets. Exit nonzero for any absent or changed file."""
from pathlib import Path
import argparse, hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--full',action='store_true')
    ap.add_argument('--root',type=Path,default=ROOT);a=ap.parse_args();root=a.root.resolve()
    plan=json.loads((root/'provenance/ASSET_PLAN.json').read_text())
    missing=[];bad=[];started=time.time()
    for i,row in enumerate(plan['files'],1):
        file=(root/row['path']).resolve()
        if not file.is_relative_to(root):raise ValueError('Unsafe manifest path')
        if not file.is_file():missing.append(row['path']);continue
        if file.stat().st_size!=row['bytes']:bad.append(row['path']+': incorrect size');continue
        if file.stat().st_size:
            with file.open('rb') as f:
                if f.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
                    bad.append(row['path']+': LFS pointer')
        if a.full and digest(file)!=row['sha256']:bad.append(row['path']+': SHA-256 differs')
        if i%500==0:print('Checked',i,'/',len(plan['files']),flush=True)
    shard_errors=[]
    for index in (root/'models/ocr/ocr_base').glob('**/*.index.json'):
        info=json.loads(index.read_text())
        for name in set(info.get('weight_map',{}).values()):
            if not (index.parent/name).is_file():shard_errors.append(str(index.relative_to(root))+': '+name)
    result={'assets_complete':not (missing or bad or shard_errors),'full_hash_check':a.full,
            'expected_assets':len(plan['files']),'expected_logical_bytes':plan['bytes'],
            'missing':missing,'changed':bad,'missing_shards':shard_errors,'elapsed_seconds':time.time()-started,
            'inference_note':'See separately executed inference tests; file integrity is not model load verification.'}
    out=root/'verification/asset_integrity.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));return 0 if result['assets_complete'] else 1

if __name__=='__main__':sys.exit(main())
