import pathlib,json,struct,hashlib,shutil,urllib.request,urllib.parse,io
from PIL import Image,ImageOps
root=pathlib.Path('packs'); out=pathlib.Path('public-mbb');out.mkdir(exist_ok=True)
families=['franco','kenzo','loft','forte','brioni','accord','maestro','lui','malta','vivo']
photos={'accord':'/Диваны/Accord/Accord без лого.png','brioni':'/Диваны/Brioni/1.png','forte':'/Диваны/Forte/Форте.jpg','kenzo':'/Диваны/Kenzo/Д1.jpg','loft':'/Диваны/Loft/Лофт 1.jpg','lui':'/Диваны/Lui/К5.png','malta':'/Диваны/Malta/3.png','vivo':'/Диваны/Vivo/Vivo.jpg'}
index={'version':1,'manufacturer':'Мебель братьев Баженовых','source':'https://disk.yandex.ru/d/k2fNT2vhxlxVeg','collections':[]}
def download_photo(path,dest):
    url='https://cloud-api.yandex.net/v1/disk/public/resources/download?'+urllib.parse.urlencode({'public_key':index['source'],'path':path})
    with urllib.request.urlopen(url,timeout=30) as r:href=json.load(r)['href']
    with urllib.request.urlopen(href,timeout=90) as r:data=r.read()
    img=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB');img.thumbnail((900,675));img.save(dest,'WEBP',quality=82)
for key in families:
    folder=root/('mbb-modules-'+key); manifests=list(folder.rglob('manifest.json'))
    assert len(manifests)==1,(key,manifests)
    p=manifests[0]; m=json.loads(p.read_text());assert m['version']==1 and m['collection']==key
    dest=out/key;dest.mkdir()
    ids=set()
    for a in m['modules']:
        name=a['file'];assert name==a['id']+'.glb' and pathlib.Path(name).name==name and a['id'] not in ids
        ids.add(a['id']);data=(p.parent/name).read_bytes()
        assert len(data)==a['bytes'] and len(data)>20 and struct.unpack_from('<III',data)==(0x46546c67,2,len(data))
        assert 0<a['triangles']<=32000 and min(a['width'],a['depth'],a['height'])>0
        a['sha256']=hashlib.sha256(data).hexdigest()
        (dest/name).write_bytes(data)
    (dest/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,separators=(',',':')))
    entry={'key':key,'count':len(m['modules']),'manifest':key+'/manifest.json','manufacturerUrl':'https://mbb.ru/product/'+key+'/'}
    if key in photos:
        try:download_photo(photos[key],dest/'card.webp');entry['card']=key+'/card.webp'
        except Exception as e:print('Official card not available',key,str(e))
    index['collections'].append(entry)
    print(key,len(m['modules']),flush=True)
assert sum(x['count'] for x in index['collections'])==181,index
(out/'index.json').write_text(json.dumps(index,ensure_ascii=False,separators=(',',':')))
(out/'README.md').write_text('FORMA / MBB original manufacturer assets, optimized GLB. Source: '+index['source']+'. Manufacturer publication approved according to project owner. Original names and unverified module status retained. Some textures and connection geometry need visual QA.\\n')
print('VALIDATED',len(index['collections']),sum(x['count'] for x in index['collections']))
