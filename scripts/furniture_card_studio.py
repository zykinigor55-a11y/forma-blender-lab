"""FORMA studio: native Blender Cycles, material calibration, reusable product cards.
Run: FORMA_INPUT=... FORMA_OUTPUT=... FORMA_IDS=01_joy,04_grace blender -b -t 4 --python-exit-code 1 --python scripts/furniture_card_studio.py
Input GLBs keep their original floor pivot and dimensions. No image generation."""
import bpy, os, math, json, re, io, tempfile
import numpy as np
from pathlib import Path
from mathutils import Vector
from PIL import Image
src=Path(os.environ['FORMA_INPUT']);out=Path(os.environ['FORMA_OUTPUT'])
for p in ('models','cards','details','blend'): (out/p).mkdir(parents=True,exist_ok=True)
ids=set(os.environ.get('FORMA_IDS','').split(','))-{''}
palette={'joy wine fabric':(112,57,65),'oat linen':(183,168,146),'smoked oak':(79,59,44),'oak':(170,142,109),'walnut':(126,91,65),'ivory boucle':(215,204,186),'sand fabric':(190,172,149),'olive fabric':(105,112,88),'graphite fabric':(78,78,76),'cognac leather':(151,87,49),'paper cord':(190,163,117)}
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
def base_name(n): return re.sub(r'\.\d{3}$','',n).lower()
def calibrate(mat):
    if not mat or not mat.use_nodes:return
    nodes=mat.node_tree.nodes; links=mat.node_tree.links
    p=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)
    if not p:return
    name=base_name(mat.name)
    fabric=any(w in name for w in ('fabric','linen','boucle','cord'))
    wood=any(w in name for w in ('oak','walnut','wood','timber'))
    leather='leather' in name
    target=palette.get(name,(190,163,117) if name.startswith('cord shade') else None)
    if fabric or wood or leather:
        rough=.88 if fabric else .48 if wood else .54
        inp=p.inputs['Roughness']
        for link in list(inp.links):links.remove(link)
        inp.default_value=rough
        if p.inputs.get('Sheen Weight'):p.inputs['Sheen Weight'].default_value=.12 if fabric else 0
        if p.inputs.get('Specular IOR Level'):p.inputs['Specular IOR Level'].default_value=.28 if fabric else .38
        for node in nodes:
            if node.type=='NORMAL_MAP':node.inputs['Strength'].default_value=.28 if fabric else .48
    if target is None:return
    inp=p.inputs['Base Color']
    # Resolve the glTF image node through any colour-factor multiply.
    def source_image(node,seen):
        if node in seen:return None
        seen.add(node)
        if node.type=='TEX_IMAGE' and node.image:return node
        for socket in node.inputs:
            for lk in socket.links:
                hit=source_image(lk.from_node,seen)
                if hit:return hit
        return None
    tex=source_image(inp.links[0].from_node,set()) if inp.is_linked else None
    if not tex:return
    im=tex.image
    try:
        if im.packed_file: image=Image.open(io.BytesIO(im.packed_file.data)).convert('RGB')
        else: image=Image.open(bpy.path.abspath(im.filepath)).convert('RGB')
        a=np.asarray(image,dtype=np.float32)
        delta=a-a.mean(axis=(0,1),keepdims=True)
        rgb=np.uint8(np.clip(np.array(target)[None,None,:]+delta*(.68 if fabric else 1.05),0,255))
        # Create a real packed sRGB PNG; no colour-space ambiguity or multiplied factor.
        tmp=Path(tempfile.gettempdir())/('forma_'+re.sub(r'[^a-zA-Z0-9]+','_',name)+'.png')
        Image.fromarray(rgb).save(tmp)
        new=bpy.data.images.load(str(tmp),check_existing=False);new.name=mat.name+' calibrated sRGB';new.colorspace_settings.name='sRGB';new.pack()
        tex.image=new;tex.interpolation='Linear'
        for lk in list(inp.links):links.remove(lk)
        links.new(tex.outputs['Color'],inp)
    except Exception as e:print('MATERIAL calibration fallback',mat.name,str(e),flush=True)
def bbox(obs):
    bpy.context.view_layer.update()
    pts=np.array([tuple(o.matrix_world@Vector(v)) for o in obs for v in o.bound_box]);return pts.min(0),pts.max(0)
def deform_v07(key,obs):
    # Reproduce the approved V07 local mesh revisions in the native Blender scene.
    lo,hi=bbox(obs);extent=hi-lo
    for o in obs:
        n=o.name.lower()
        if o.type!='MESH':continue
        inv=o.matrix_world.inverted();mw=o.matrix_world.copy()
        for v in o.data.vertices:
            x,y,z=mw@v.co
            if key in ('01_joy','04_grace') and any(k in n for k in ('back seam','wing underside','arm shell')):
                side=smooth((abs(x)-.12)/.14);lower=smooth((.66-z)/.19)
                if key=='01_joy':y+=.017*side*lower;z+=.013*side*lower
                else:y+=.019*side*lower;z+=.008*side*lower;x*=1-.025*side*lower
            if key in ('01_joy','04_grace') and ('seat pad' in n or 'perimeter seam' in n):
                z0=.440 if key=='01_joy' else .433
                z+=.006*smooth((z-z0)/.024)*(1-np.clip((x/.25)**2+(y/.24)**2,0,1))
            if key=='11_bok' and 'sculpted crescent' in n:
                w=smooth((z-.62)/.065);z+=w*(-.13*(z-.713));x*=1-.018*w
            if key=='08_ch24' and 'solid y back splat' in n:
                w=smooth((z-.43)/.055)*(1-smooth((z-.58)/.10));x*=1+.15*w
            if key=='08_ch24' and 'front leg with rounded seat horn' in n:z-=.007*smooth((z-.43)/.025)
            v.co=inv@Vector((x,y,z))
        o.data.update()
    lo2,hi2=bbox(obs);f=extent/np.maximum(hi2-lo2,1e-9);c=(lo2+hi2)/2;c[2]=lo2[2]
    for o in obs:
        inv=o.matrix_world.inverted();mw=o.matrix_world.copy()
        for v in o.data.vertices:v.co=inv@Vector((np.array(mw@v.co)-c)*f)
        o.data.update()
def aim(o,t):o.rotation_euler=(Vector(t)-o.location).to_track_quat('-Z','Y').to_euler()
def setup_studio(lo,hi):
    scene=bpy.context.scene
    scene.render.engine='CYCLES';scene.cycles.samples=int(os.environ.get('FORMA_SAMPLES','40'))
    scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.04
    # Ubuntu's bundled Blender may not include OIDN.
    scene.cycles.use_denoising=False
    scene.cycles.max_bounces=6;scene.cycles.diffuse_bounces=3;scene.cycles.glossy_bounces=3
    scene.render.resolution_x=768;scene.render.resolution_y=768;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA'
    scene.render.film_transparent=True
    scene.view_settings.view_transform='AgX'
    scene.view_settings.exposure=.20
    world=bpy.data.worlds.new('Soft neutral studio');world.use_nodes=True
    world.node_tree.nodes['Background'].inputs['Color'].default_value=(.55,.56,.58,1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value=.35;scene.world=world
    center=(lo+hi)/2;h=hi[2]-lo[2];scale=max(hi-lo);target=Vector((center[0],center[1],lo[2]+h*.48))
    bpy.ops.mesh.primitive_plane_add(size=scale*60,location=(center[0],center[1],lo[2]-.001))
    floor=bpy.context.object;floor.name='Shadow catcher';floor.is_shadow_catcher=True
    def light(name,relative,power,size):
        d=bpy.data.lights.new(name,'AREA');d.energy=power*scale**2;d.shape='DISK';d.size=size*scale
        o=bpy.data.objects.new(name,d);scene.collection.objects.link(o);o.location=target+Vector(relative)*scale;aim(o,target)
    light('Large key softbox',(-3,-4,5),260,3.4);light('Broad fill',(3,-2,3),145,3.0);light('Soft rim',(1,3,4),220,2.7)
    cam=bpy.data.objects.new('Card camera',bpy.data.cameras.new('Card camera'));scene.collection.objects.link(cam);scene.camera=cam;cam.data.type='ORTHO'
    cam.location=target+Vector((2.5,-4,2.05))*scale;aim(cam,target)
    # Fit projected bounding-box corners with consistent margin for chairs, tables, sofas.
    q=cam.rotation_euler.to_quaternion().inverted()
    corners=[q@Vector((x,y,z))-q@target for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
    cam.data.ortho_scale=max(max(abs(v.x) for v in corners),max(abs(v.y) for v in corners))*2.28
    return scene,cam,target,scale
def run(file):
    key=file.stem;bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(file))
    obs=[o for o in bpy.context.scene.objects if o.type=='MESH']
    if not obs:raise RuntimeError('No geometry '+key)
    # V06 is the input only for the four independently rebuilt chairs.
    if key in ('01_joy','04_grace','08_ch24','11_bok') and os.environ.get('FORMA_V07','1')=='1':deform_v07(key,obs)
    for mat in list({m for o in obs for m in o.data.materials if m}):calibrate(mat)
    lo,hi=bbox(obs)
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:o.select_set(True)
    bpy.context.view_layer.objects.active=obs[0]
    bpy.ops.export_scene.gltf(filepath=str(out/'models'/(key+'.glb')),export_format='GLB',use_selection=True,export_tangents=True)
    scene,cam,t,s=setup_studio(lo,hi)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'blend'/(key+'.blend')))
    scene.render.filepath=str(out/'cards'/(key+'.png'));bpy.ops.render.render(write_still=True)
    # Extra inspection close-up for the four priority models only.
    if key in ('01_joy','04_grace','08_ch24','11_bok'):
        dt=Vector((t.x,t.y,lo[2]+(hi[2]-lo[2])*.69))
        cam.location=dt+Vector((2.5,-4,2.8))*s;aim(cam,dt);cam.data.ortho_scale=s*.82
        scene.render.filepath=str(out/'details'/(key+'.png'));bpy.ops.render.render(write_still=True)
    # Transparent master + lightweight light/dark catalog thumbnails.
    im=Image.open(out/'cards'/(key+'.png')).convert('RGBA')
    for name,bg in [('light',(239,237,232)),('dark',(46,45,43))]:
        dest=Image.new('RGBA',im.size,(*bg,255));dest.alpha_composite(im);dest.convert('RGB').resize((512,512),Image.Resampling.LANCZOS).save(out/'cards'/(key+'_'+name+'.webp'),quality=90)
    print('CARD DONE',key,tuple(hi-lo),flush=True)
    return {'id':key,'model':'models/'+key+'.glb','card':'cards/'+key+'.png','light':'cards/'+key+'_light.webp','dark':'cards/'+key+'_dark.webp','dimensions_m':[round(float(v),4) for v in hi-lo]}
files=[p for p in sorted(src.glob('*.glb')) if not ids or p.stem in ids]
if not files:raise RuntimeError('No matching GLB files')
if ids and {p.stem for p in files}!=ids:raise RuntimeError('Missing assets '+str(ids-{p.stem for p in files}))
results=[]
for f in files:
    results.append(run(f))
    (out/'catalog.json').write_text(json.dumps(results,indent=2))
print('COMPLETE',len(results),flush=True)
