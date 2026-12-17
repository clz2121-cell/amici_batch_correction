import argparse, hashlib, json, pathlib, urllib.request, shutil
p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args(); out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
url='https://zenodo.org/api/records/21319752'
with urllib.request.urlopen(url,timeout=60) as f: meta=json.load(f)
(out/'record.json').write_text(json.dumps(meta,indent=2))
for item in meta['files']:
    name=item['key']; target=out/pathlib.Path(name).name; checksum=item['checksum']; alg,expected=checksum.split(':',1)
    def digest(path):
        h=hashlib.new(alg)
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()
    if not target.exists() or digest(target)!=expected:
        tmp=target.with_suffix(target.suffix+'.part')
        with urllib.request.urlopen(item['links']['self'],timeout=120) as f,tmp.open('wb') as g: shutil.copyfileobj(f,g)
        if digest(tmp)!=expected: raise ValueError(f'Checksum mismatch: {name}')
        tmp.replace(target)
    print(target, target.stat().st_size, checksum,flush=True)
