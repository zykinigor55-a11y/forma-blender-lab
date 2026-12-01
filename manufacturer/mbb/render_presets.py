import pathlib,json,io,urllib.request,hashlib,struct
import numpy as np
import trimesh,cv2
BASE='https://raw.githubusercontent.com/zykinigor55-a11y/forma-blender-lab/mbb-assets-v1/'
PRESETS='https://raw.githubusercontent.com/zykinigor55-a11y/forma-visual/d5538c40caed76e469bd9983631c34c4a17ffbb1/editor/assets/mbb/presets-v1.json'
def get(url):
    with urllib.request.urlopen(url,timeout=70) as r:return r.read()
presets=json.loads(get(PRESETS))['presets'];assert len(presets)==20
out=pathlib.Path('public-presets');out.mkdir()
cache={}
def load(a,p):
    key=p['id']
    if key not in cache:
        data=get(BASE+a['family']+'/'+p['file'])
        assert len(data)==p['bytes'] and hashlib.sha256(data).hexdigest()==p['sha256']
        assert struct.unpack_from('<III',data)==(0x46546c67,2,len(data))
        cache[key]=data
    s=trimesh.load(io.BytesIO(cache[key]),file_type='glb',force='scene',process=False)
    m=s.to_geometry()
    m.apply_scale(p['unitScale'])
    lo,hi=m.bounds;dims=hi-lo
    assert np.max(np.abs(dims-np.array([p['width'],p['height'],p['depth']])))<.075,(key,dims)
    m.apply_translation([p['x']-(lo[0]+hi[0])/2,-lo[1],p['z']-(lo[2]+hi[2])/2])
    return m
def render(m,angle=(.48,.65,1),size=(760,480)):
    v=m.vertices;f=m.faces;d=np.array(angle);d=d/np.linalg.norm(d);right=np.cross([0,1,0],d);right/=np.linalg.norm(right);up=np.cross(d,right)
    p=v@np.stack([right,up,d]).T;uv=p[:,:2];c=(uv.min(0)+uv.max(0))/2
    scale=min((size[0]-70)/max(np.ptp(uv[:,0]),.001),(size[1]-65)/max(np.ptp(uv[:,1]),.001))
    q=np.round((uv-c)*scale*[1,-1]+np.array(size)/2).astype(np.int32)
    img=np.full((size[1],size[0],3),[225,230,235],np.uint8)
    # Neutral clay visualization of the original geometry, not an AI image or a material-accurate photograph.
    n=m.face_normals;light=np.array([-.4,.8,.5]);light/=np.linalg.norm(light)
    shade=np.clip(171+54*(n@light),90,228).astype(int)
    order=np.argsort(p[f,2].mean(1))
    for i in order:
        c=int(shade[i]);cv2.fillConvexPoly(img,q[f[i]],(max(c-12,0),max(c-5,0),c))
    return img
report=[]
for a in presets:
    m=trimesh.util.concatenate([load(a,p) for p in a['parts']]);dims=m.extents
    assert np.max(np.abs(dims-np.array([a['width'],a['height'],a['length']])))<.09,(a['key'],dims)
    assert len(m.faces)<=100000
    folder=out/a['key'];folder.mkdir()
    cv2.imwrite(str(folder/'card.jpg'),render(m),[cv2.IMWRITE_JPEG_QUALITY,88])
    report.append({'key':a['key'],'dimensions':dims.tolist(),'triangles':len(m.faces),'preview':'neutral geometry render','sourceParts':[p['id'] for p in a['parts']]})
    print(a['key'],dims.tolist(),len(m.faces),flush=True)
(out/'report.json').write_text(json.dumps(report,indent=2))
print('MBB_20_PRESETS_GEOMETRY_OK')
