"""Create a complete package inventory without including runtime credentials."""
from pathlib import Path
import hashlib,json,time,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    integrity=json.loads((ROOT/'verification/asset_integrity.json').read_text())
    if not integrity['assets_complete'] or not integrity['full_hash_check']:
        raise RuntimeError('A complete full-hash asset check must pass before finalizing')
    files={}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():continue
        name=path.relative_to(ROOT).as_posix()
        if name=='PACKAGE_MANIFEST.json' or name.startswith(('runtime/','models/ocr/runtime/','environments/runtimes/')) or '__pycache__' in path.parts or path.suffix in ['.pyc','.partial']:
            continue
        with path.open('rb') as f:hashed=hashlib.file_digest(f,'sha256').hexdigest()
        files[name]={'bytes':path.stat().st_size,'sha256':hashed}
    manifest={'format':1,'scope':'Independent backend code, complete selected research assets and supporting files',
              'files':files,'excluded':'Generated runtime state/secrets, installed environments, Python caches and this manifest itself',
              'logical_bytes':sum(x['bytes'] for x in files.values())}
    (ROOT/'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Manifest:',len(files),'files;',round(manifest['logical_bytes']/2**30,3),'GiB')

if __name__=='__main__':main()
