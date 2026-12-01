import bpy, sys, pathlib, json, math, hashlib
from mathutils import Vector, Matrix
args=sys.argv[sys.argv.index('--')+1:];key=args[0];src=pathlib.Path(args[1]);out=pathlib.Path(args[2]);out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
if src.suffix.lower()=='.fbx':bpy.ops.import_scene.fbx(filepath=str(src),use_image_search=True)
elif src.suffix.lower()=='.obj':bpy.ops.wm.obj_import(filepath=str(src))
else:raise RuntimeError('Select FBX or OBJ')
# Only individually separated candidate objects confirmed by source inventory.
# Original object names are not automatically manufacturer SKUs.
exclude={'kenzo':{'Сфера'},'forte':{'ПШ 51..003'},'loft':{'Box031.002'},'accord':{'0031','0032','0046'},'lui':set()}.get(key,set())
bpy.context.view_layer.update()
def bounds(o):
    pts=[o.matrix_world@Vector(p) for p in o.bound_box]
    return Vector(tuple(min(p[i] for p in pts) for i in range(3))),Vector(tuple(max(p[i] for p in pts) for i in range(3)))
models=[]
for o in bpy.context.scene.objects:
    if o.type!='MESH' or o.name in exclude:continue
    if key!='brioni' and o.parent:continue
    if key=='brioni' and o.name.startswith('Плоскость'):continue
    lo,hi=bounds(o);d=hi-lo
    if not (.025<=d.x<=3.5 and .25<=d.y<=3.5 and .20<=d.z<=1.3 and len(o.data.vertices)>20):continue
    models.append((o,lo,hi))
# Brioni's plinths are separately modelled: include only base pieces wholly
# contained in the upholstered section's footprint. Ambiguous pieces omitted
# from export rather than misassigning them.
if key=='brioni':
    bases=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.name.startswith('Плоскость')]
    full=[]
    for o,lo,hi in models:
        matched=[]
        for base in bases:
            bl,bh=bounds(base);d=bh-bl
            if d.x<.005 or d.y<.005 or d.z<.003:continue
            if all(bl[k]>=lo[k]-.035 and bh[k]<=hi[k]+.035 for k in (0,1)) and bh.z<=lo.z+.12 and bl.z<lo.z:
                matched.append(base)
        if matched:full.append((o,lo,hi,matched))
    models=[(o,Vector(tuple(min([lo[k]]+[bounds(m)[0][k] for m in ms]) for k in range(3))),Vector(tuple(max([hi[k]]+[bounds(m)[1][k] for m in ms]) for k in range(3))),ms) for o,lo,hi,ms in full]
else:models=[(o,lo,hi,[]) for o,lo,hi in models]
if not models:raise RuntimeError('No eligible separated candidate meshes')
files={}
for p in pathlib.Path('work/extracted').rglob('*'):
    if p.is_file():files.setdefault(p.name.casefold(),p)
missing=[]
for img in bpy.data.images:
    if img.source!='FILE' or img.packed_file:continue
    p=pathlib.Path(bpy.path.abspath(img.filepath))
    if not p.is_file():
        found=files.get(p.name.casefold())
        if found:img.filepath=str(found)
        else:missing.append(img.name);continue
    try:
        img.reload()
        if max(img.size)>1024:
            f=1024/max(img.size);img.scale(max(1,round(img.size[0]*f)),max(1,round(img.size[1]*f)))
        img.pack()
    except Exception as e:missing.append(img.name+': '+str(e))
manifest={'version':1,'collection':key,'source':src.name,'units':'m','axis':'Y-up','verifiedConnectors':False,'missingTextures':missing,'modules':[]}
for i,(o,lo,hi,base_parts) in enumerate(models,1):
    dims=hi-lo
    copies=[]
    for original in [o]+base_parts:
        obj=original.copy();obj.data=original.data.copy();bpy.context.scene.collection.objects.link(obj)
        obj.parent=None;obj.matrix_world=Matrix.Translation(Vector((-(lo.x+hi.x)/2,-(lo.y+hi.y)/2,-lo.z)))@original.matrix_world
        copies.append(obj)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in copies:obj.select_set(True)
    obj=copies[0];bpy.context.view_layer.objects.active=obj
    if len(copies)>1:bpy.ops.object.join()
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    obj.data.calc_loop_triangles();before=len(obj.data.loop_triangles)
    if before>30000:
        mod=obj.modifiers.new('FORMA LOD','DECIMATE');mod.ratio=30000/before;mod.use_collapse_triangulate=True;bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.data.calc_loop_triangles();tri=len(obj.data.loop_triangles)
    module_id=f'{key}-{i:02d}';filename=module_id+'.glb'
    bpy.ops.export_scene.gltf(filepath=str(out/filename),export_format='GLB',use_selection=True,export_yup=True,export_animations=False)
    if tri>32000:raise RuntimeError('LOD budget exceeded')
    manifest['modules'].append({'id':module_id,'sourceObject':o.name,'file':filename,'width':round(dims.x,5),'depth':round(dims.y,5),'height':round(dims.z,5),'triangles':tri,'bytes':(out/filename).stat().st_size,'role':'unverified','connectors':[],'sourceParts':[o.name]+[x.name for x in base_parts]})
    bpy.data.objects.remove(obj,do_unlink=True)
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=True,indent=2))
print('MBB_MODULE_EXPORT_OK',key,len(manifest['modules']))
