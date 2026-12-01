import sys, pathlib, json, urllib.request, urllib.parse, hashlib, subprocess, re, shutil
key=sys.argv[1]
root=pathlib.Path('work').resolve(); root.mkdir(exist_ok=True)
out=pathlib.Path('output').resolve();out.mkdir(exist_ok=True)
source='https://disk.yandex.ru/d/k2fNT2vhxlxVeg'
api='https://cloud-api.yandex.net/v1/disk/public/resources'
path=json.loads(pathlib.Path('manufacturer/mbb/selection.json').read_text())[key]
def request(suffix=''):
    u=api+suffix+'?'+urllib.parse.urlencode({'public_key':source,'path':path})
    with urllib.request.urlopen(u,timeout=60) as r:return json.load(r)
info=request()
archive=root/pathlib.Path(path).name
with urllib.request.urlopen(request('/download')['href'],timeout=120) as r,archive.open('wb') as f:shutil.copyfileobj(r,f)
assert archive.stat().st_size==info['size']
h=hashlib.sha256()
with archive.open('rb') as f:
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
assert not info.get('sha256') or info['sha256']==h.hexdigest()
def unpack(p,d):
    d.mkdir(exist_ok=True,parents=True)
    attempts=[['unrar','x','-o+','-idq',str(p),str(d)+'/']] if p.suffix.lower()=='.rar' else []
    attempts += [['7zz','x','-y','-bso0','-bsp0',str(p),'-o'+str(d)],['7z','x','-y','-bso0','-bsp0',str(p),'-o'+str(d)],['bsdtar','-xf',str(p),'-C',str(d)]]
    for cmd in attempts:
        try:
            subprocess.run(cmd,check=True)
            break
        except (subprocess.CalledProcessError,OSError):
            shutil.rmtree(d);d.mkdir(parents=True)
    else:raise RuntimeError('Archive extraction failed: '+str(p))
    if any(x.is_symlink() for x in d.rglob('*')):raise RuntimeError('Symlink in archive')
folder=root/'extracted';unpack(archive,folder)
for _ in range(3):
    nested=[p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.zip','.rar','.7z') and not p.with_name(p.stem+'_unpacked').exists() and not any(x in p.stem.lower() for x in ['texture','текстур','max','dwg'])]
    for p in nested[:30]:unpack(p,p.with_name(p.stem+'_unpacked'))
    if not nested:break
models=[p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.fbx','.obj','.glb','.gltf','.blend')]
# Prefer FBX preserving hierarchy, and named whole collection / configuration.
def score(p):
    n=p.stem.lower()
    return (not any(x in n for x in ('chair','pouf','кресло','пуф')),key in n,p.suffix.lower()=='.fbx',p.stat().st_size)
models.sort(key=score,reverse=True)
report={'model':key,'official_source':source,'archive_path':path,'archive_bytes':archive.stat().st_size,'sha256':h.hexdigest(),'candidates':[{'path':str(p.relative_to(folder)),'bytes':p.stat().st_size} for p in models],'review_required':True}
(out/'source.json').write_text(json.dumps(report,ensure_ascii=True,indent=2))
if not models:raise RuntimeError('No Blender-compatible file in archive')
# All available file names recorded. Render up to three distinct candidates for manual configuration review.
chosen=[];stems=set()
for p in models:
    if (p.stem.casefold(),p.suffix.lower()) in stems:continue
    stems.add((p.stem.casefold(),p.suffix.lower()));chosen.append(p)
    if len(chosen)==3:break
(root/'candidates.json').write_text(json.dumps([str(p) for p in chosen],ensure_ascii=True))
print('Verified archive and candidate list',report,flush=True)
