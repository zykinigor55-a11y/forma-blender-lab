"""Download the 25 selected public-domain seating assets and render their actual geometry.
No substitutes. Errors are recorded per model; output is not an approved production catalog."""
import json, os, re, urllib.request, urllib.parse, hashlib, math, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(os.environ.get('FORMA_OUTPUT','output/seating-cc0')).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
POLY=['modern_arm_chair_01','mid_century_lounge_chair','dining_chair_02','chinese_armchair','ArmChair_01','Rockingchair_01','gallinera_chair']
INNER=['arc-oak-upholstered-dining-chair-09932cbc','gather-dining-armchair-ee459660','loop-loop-arm-dining-chair-a8ae772c','wish-y-back-dining-chair-ed699367','form-molded-shell-chair-f80e3a9e','windsor-spindle-dining-chair-27c752b8','crossley-cross-back-dining-chair-021d7599','rue-bistro-armchair-292cb3d6','ember-leather-and-walnut-lounge-chair-9b9f3689','shelter-wingback-armchair-df6745bb','plyform-bent-plywood-lounge-chair-a227a417','sail-canvas-sling-lounge-chair-32c4ff07','ribbon-cantilever-lounge-chair-dbd65e7c']
MINT=[('fabric-recliner-chair','9625307d75e7878648dc0c54d05a2fb3fb7b2c0c8326b5d5a5088200dd98bbc1',1.0),('leather-armchair','5833f4b6021f780e018a44eeb9d835330bdb0bcbba3432cf1b1750e9f37551df',.83),('mid-century-modern-armchair','841847e7c55c9317e794197687afa86c17f40d6aa40d994d3bbbc3dee6dede07',.85),('oak-dining-chair','b431d776e3021732012c574d50da1494cb7a722ab94d587be68d423ced6ffbec',.90),('office-desk-chair','7c75358dfba7a5ba2fce6827c1a0325bec7bcff6617c6520e639806dc5fe9377',1.18)]
ROWS=[]
for i,s in enumerate(POLY,1):ROWS.append(dict(id=f'{i:02d}_{s}',source='Poly Haven',slug=s,page='https://polyhaven.com/a/'+s,license='CC0',license_url='https://polyhaven.com/license'))
for i,s in enumerate(INNER,8):ROWS.append(dict(id=f'{i:02d}_{s.rsplit("-",1)[0]}',source='Innerscene',slug=s,page='https://www.innerscene.com/tools/library/3d-parts/'+s,license='CC0'))
for i,(s,h,z) in enumerate(MINT,21):ROWS.append(dict(id=f'{i:02d}_{s}',source='Mint',slug=s,page='https://mint.gg/free-3d-models/'+s,download='https://cdn.mint.gg/owned-artifacts/'+h,estimated_height=z,license='CC0'))
lo,hi=map(int,os.environ.get('FORMA_RANGE','1-25').split('-'))
rows=ROWS[lo-1:hi]
def get(url):
    if urllib.parse.urlparse(url).scheme!='https':raise ValueError('Non HTTPS URL')
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'FORMA furniture intake/1.0','Accept':'*/*'}),timeout=45) as f:
        data=f.read(200*1024*1024+1)
        if len(data)>200*1024*1024:raise ValueError('Download limit exceeded')
        return data
def safe_write(base,rel,content):
    dest=(base/urllib.parse.unquote(rel)).resolve()
    if not dest.is_relative_to(base.resolve()):raise ValueError('Unsafe path')
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(content)
    return dest
def find_gltf(obj):
    if isinstance(obj,dict):
        if isinstance(obj.get('url'),str) and obj['url'].split('?')[0].endswith('.gltf'):yield obj
        for v in obj.values():yield from find_gltf(v)
    elif isinstance(obj,list):
        for v in obj:yield from find_gltf(v)
def download(r):
    base=ROOT/'originals'/r['id'];base.mkdir(parents=True,exist_ok=True)
    try:
        if r['source']=='Poly Haven':
            api='https://api.polyhaven.com/files/'+r['slug']
            meta=json.loads(get(api));(base/'source-api.json').write_text(json.dumps(meta,indent=2))
            choices=list(find_gltf(meta.get('gltf',meta)))
            if not choices:raise ValueError('No glTF offered')
            chosen=next((v for v in choices if '_2k.gltf' in v['url']),next((v for v in choices if '_1k.gltf' in v['url']),None))
            if not chosen:raise ValueError('No 1K/2K glTF')
            u=chosen['url'];raw=get(u);gltf=json.loads(raw);f=safe_write(base,Path(urllib.parse.urlsplit(u).path).name,raw)
            includes=chosen.get('include',{})
            for item in gltf.get('buffers',[])+gltf.get('images',[]):
                uri=item.get('uri','')
                if not uri or uri.startswith('data:'):continue
                spec=includes.get(uri,{})
                dep=spec.get('url') if isinstance(spec,dict) else None
                data=get(dep or urllib.parse.urljoin(u,uri));safe_write(base,uri,data)
            r.update(file=str(f),download=u,license_evidence='Poly Haven CC0 asset license; official API download')
        else:
            page=get(r['page']).decode('utf-8','replace')
            if not re.search(r'\bCC0\b',page,re.I):raise ValueError('CC0 evidence missing on source page')
            u=r.get('download') or 'https://www.innerscene.com/api/library/'+r['slug']+'/download'
            raw=get(u)
            if raw[:4]!=b'glTF' or len(raw)<20:raise ValueError('Not a GLB')
            import struct
            if struct.unpack_from('<II',raw,4)!=(2,len(raw)):raise ValueError('Invalid GLB header')
            f=safe_write(base,'source.glb',raw);r.update(file=str(f),download=u,license_evidence='CC0 stated on asset page')
        r['sha256']=hashlib.sha256(Path(r['file']).read_bytes()).hexdigest();r['status']='downloaded'
    except Exception as e:r.update(status='download_failed',error=str(e))
    print(r['id'],r['status'],r.get('error',''),flush=True)
    return r
with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(download,rows))
(ROOT/'intake.json').write_text(json.dumps(results,indent=2))
print('DOWNLOADED',sum(r['status']=='downloaded' for r in results),'/',len(results),flush=True)
