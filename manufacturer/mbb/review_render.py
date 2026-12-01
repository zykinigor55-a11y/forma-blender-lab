import bpy, sys, pathlib, json, math, os
from mathutils import Vector, Matrix
args=sys.argv[sys.argv.index('--')+1:]
src=pathlib.Path(args[0]);out=pathlib.Path(args[1]);out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
if src.suffix.lower()=='.fbx':bpy.ops.import_scene.fbx(filepath=str(src),use_image_search=True)
elif src.suffix.lower()=='.obj':bpy.ops.wm.obj_import(filepath=str(src))
elif src.suffix.lower() in ('.glb','.gltf'):bpy.ops.import_scene.gltf(filepath=str(src))
elif src.suffix.lower()=='.blend':bpy.ops.wm.open_mainfile(filepath=str(src));scene=bpy.context.scene
else:raise RuntimeError('Unsupported source')
meshes=[o for o in scene.objects if o.type=='MESH' and not o.hide_render]
if not meshes:raise RuntimeError('Empty source')
bpy.context.view_layer.update()
def object_record(o):
    pts=[o.matrix_world@Vector(p) for p in o.bound_box] if o.type=='MESH' else []
    return {'name':o.name,'type':o.type,'parent':o.parent.name if o.parent else None,'collections':[c.name for c in o.users_collection],'world_bounds':[[min(p[i] for p in pts) for i in range(3)],[max(p[i] for p in pts) for i in range(3)]] if pts else None,'vertices':len(o.data.vertices) if o.type=='MESH' else None}
(out/'object-inventory.json').write_text(json.dumps({'source':src.name,'collections':[{'name':c.name,'objects':[o.name for o in c.objects],'children':[ch.name for ch in c.children]} for c in bpy.data.collections],'objects':[object_record(o) for o in scene.objects],'note':'Object boundaries are not verified module boundaries. Compare against official configuration diagrams before assigning SKUs.'},indent=2,ensure_ascii=True))
if os.environ.get('MBB_INVENTORY_ONLY')=='1':
    print('SOURCE_GEOMETRY_INVENTORY_OK',len(meshes))
    sys.exit(0)
def bounds():
    pts=[o.matrix_world@Vector(p) for o in meshes for p in o.bound_box]
    lo=Vector(tuple(min(p[i] for p in pts) for i in range(3)));hi=Vector(tuple(max(p[i] for p in pts) for i in range(3)))
    return lo,hi
# Preserve imported geometry and dimensions after unit normalization, do not invent design.
lo,hi=bounds();raw=hi-lo
scales=[f for f in (1,.1,.01,.001,.0001,10) if .38<=raw.z*f<=1.7 and .55<=max(raw.x,raw.y)*f<=9]
if len(scales)!=1:raise RuntimeError('Ambiguous source units or configuration bounds '+str(tuple(raw)))
factor=scales[0]
transform=Matrix.Translation(Vector((-(lo.x+hi.x)*factor/2,-(lo.y+hi.y)*factor/2,-lo.z*factor)))@Matrix.Scale(factor,4)
world={o:o.matrix_world.copy() for o in meshes}
for o in meshes:o.parent=None;o.matrix_world=transform@world[o]
for o in list(scene.objects):
    if o not in meshes:bpy.data.objects.remove(o,do_unlink=True)
bpy.context.view_layer.update()
lo,hi=bounds();size=hi-lo
# Link actual external texture files by filename where possible; flag unresolved materials.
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
        else:missing.append(img.name)
    try:img.reload()
    except Exception:pass
# Studio lighting only. Preserve material slots, no fabricated brand textures.
for o in meshes:
    for p in o.data.polygons:
        if p.use_smooth:continue
# Render real source mesh, not generated illustration.
def mat(name,c,r):
    m=bpy.data.materials.new(name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*c,1);bs.inputs['Roughness'].default_value=r;return m
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.004));bpy.context.object.data.materials.append(mat('FORMA neutral studio',(.54,.51,.47),.87))
def aim(o,p):o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
for loc,power,sz in [((-4,-5,6),1100,4),((4,-2,4),480,3),((0,4,5),780,3)]:
    bpy.ops.object.light_add(type='AREA',location=loc);l=bpy.context.object;l.data.energy=power;l.data.shape='DISK';l.data.size=sz;aim(l,(0,0,size.z*.5))
scene.world=bpy.data.worlds.new('FORMA studio');scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.8,.78,.74,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.35
bpy.ops.object.camera_add();cam=bpy.context.object;scene.camera=cam;cam.data.type='ORTHO'
span=max(size.x,size.y);target=(0,0,size.z*.48)
scene.render.engine='CYCLES';scene.cycles.samples=24;scene.cycles.use_denoising=True
scene.view_settings.view_transform='AgX';scene.render.resolution_x=1000;scene.render.resolution_y=750;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
for label,loc in [('card',(span*.65,-span*1.4,span*.64)),('front',(0,-span*2,size.z*.65))]:
    cam.location=loc;aim(cam,target);cam.data.ortho_scale=span*1.32
    scene.render.filepath=str(out/(label+'.png'));bpy.ops.render.render(write_still=True)
(out/'review.json').write_text(json.dumps({'source_file':src.name,'source_units_scale':factor,'dimensions_m':list(size),'missing_textures':missing,'mesh_count':len(meshes),'review_required':True,'note':'Candidate from original archive. Orientation, configuration, materials and scale need visual approval before catalog export.'},indent=2))
