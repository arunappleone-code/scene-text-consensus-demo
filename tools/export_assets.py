"""Copy immutable research assets into this bundle; never alter the sources."""
from pathlib import Path
import argparse, hashlib, json, shutil, time, os

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)

def plan(ocr, yolo):
    original = read(ocr/'PACKAGE_MANIFEST.json')
    rows = [{'source': str(ocr/name), 'path': 'models/ocr/'+name, **meta}
            for name, meta in original['files'].items()]
    rows.append({'source': str(ocr/'PACKAGE_MANIFEST.json'),
                 'path':'models/ocr/PACKAGE_MANIFEST.json',
                 'bytes':(ocr/'PACKAGE_MANIFEST.json').stat().st_size,
                 'sha256':sha(ocr/'PACKAGE_MANIFEST.json')})
    ym = read(yolo/'manifest.json')
    for entry in ym['models']:
        rows.append({'source':str(yolo/entry['file']),
                     'path':'models/yolo/'+entry['file'],
                     'bytes':entry['bytes'], 'sha256':entry['sha256']})
    rows.append({'source':str(yolo/'manifest.json'), 'path':'models/yolo/manifest.json',
                 'bytes':(yolo/'manifest.json').stat().st_size,
                 'sha256':sha(yolo/'manifest.json')})
    # Large files first: obtain a useful disk-compression estimate immediately.
    return sorted(rows, key=lambda x: -x['bytes'])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ocr-source', type=Path, required=True)
    ap.add_argument('--yolo-source', type=Path, required=True)
    ap.add_argument('--destination', type=Path, default=ROOT)
    ap.add_argument('--plan-only', action='store_true')
    a=ap.parse_args(); dest=a.destination.resolve()
    rows=plan(a.ocr_source.resolve(),a.yolo_source.resolve())
    for row in rows:
        s=Path(row['source']); t=(dest/row['path']).resolve()
        if not t.is_relative_to(dest) or t==s.resolve():
            raise ValueError('Export must use a separate destination')
        if not s.is_file() or s.stat().st_size!=row['bytes']:
            raise ValueError('Missing/truncated source: '+str(s))
    save(dest/'provenance/ASSET_PLAN.json', {'files': rows, 'bytes':sum(x['bytes'] for x in rows)})
    print('Assets:',len(rows),'Logical GiB:',round(sum(x['bytes'] for x in rows)/2**30,3),flush=True)
    if a.plan_only:return
    started=time.time();done_bytes=0
    for i,row in enumerate(rows,1):
        target=dest/row['path'];source=Path(row['source'])
        if target.exists() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256']:
            done_bytes+=row['bytes'];continue
        # NTFS compression can reduce physical use. Never consume the last 128 MiB.
        if shutil.disk_usage(dest).free<128*2**20:
            raise OSError('Less than 128 MiB free; export stopped safely. Free space and rerun.')
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp=target.with_name(target.name+'.partial')
        h=hashlib.sha256()
        with source.open('rb') as src, tmp.open('wb') as out:
            while chunk:=src.read(8*2**20):
                if shutil.disk_usage(dest).free<128*2**20:
                    raise OSError('Disk reserve reached. Free space and rerun; source is untouched.')
                out.write(chunk);h.update(chunk)
        if h.hexdigest()!=row['sha256'] or tmp.stat().st_size!=row['bytes']:
            raise ValueError('Source hash mismatch: '+str(source))
        tmp.replace(target)
        done_bytes+=row['bytes']
        if row['bytes']>20*2**20 or i%250==0:
            elapsed=time.time()-started
            print(f'{i}/{len(rows)} | {done_bytes/2**30:.2f} GiB | {elapsed:.0f}s | {row["path"]}',flush=True)
        save(dest/'verification/export_progress.json',{'files_done':i,'files_total':len(rows),
             'bytes_done':done_bytes,'bytes_total':sum(x['bytes'] for x in rows),
             'elapsed_seconds':time.time()-started,'complete':False})
    # Re-read destination bytes; successful copying alone is not integrity verification.
    for row in rows:
        if sha(dest/row['path'])!=row['sha256']:
            raise ValueError('Destination verification failed: '+row['path'])
    save(dest/'verification/export_progress.json',{'files_done':len(rows),'files_total':len(rows),
         'bytes_done':done_bytes,'elapsed_seconds':time.time()-started,'complete':True,
         'checks':'All source hashes and independent destination hashes match'})
    print('All assets exported and independently hash-verified.',flush=True)

if __name__=='__main__': main()
