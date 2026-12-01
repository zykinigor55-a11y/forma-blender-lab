import bpy, pathlib, json, sys
from mathutils import Vector, Matrix
root=pathlib.Path('work/extracted').resolve()
out=pathlib.Path('modules').resolve();out.mkdir(exist_ok=True)
manifest={'version':1,'collection':'maestro','source':'Official Maestro FBX archive','units':'m','axis':'Y-up','verifiedConnectors':False,'missingTextures':[],'modules':[]}
sources=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower()=='.fbx')
assert len(sources)==8, f'Expected 8 official FBX files; found {len(sources)}'
for i,src in enumerate(sources,1):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(src),use_image_search=True)
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
    if not meshes:raise RuntimeError('No mesh '+src.name)
    bpy.context.view_layer.update()
    def bbox(o):
        pts=[o.matrix_world@Vector(p) for p in o.bound_box]
        return Vector(tuple(min(p[k] for p in pts) for k in range(3))),Vector(tuple(max(p[k] for p in pts) for k in range(3)))
    boxes={o:bbox(o) for o in meshes}
    raw_height=max(hi.z for lo,hi in boxes.values())-min(lo.z for lo,hi in boxes.values())
    scales=[f for f in (1,.1,.01,.001,.0001,10,100,1000) if .35<=raw_height*f<=1.5]
    if len(scales)!=1:raise RuntimeError('Ambiguous vertical scale '+src.name+': '+str(raw_height))
    factor=scales[0]
    # Partition only spatially disconnected object groups; no guessed factory connector points.
    def near(a,b):
        lo,hi=boxes[a];l,h=boxes[b]
        return all(max(0,l[k]-hi[k],lo[k]-h[k])*factor<=.065 for k in (0,1))
    groups=[]
    remaining=set(meshes)
    while remaining:
        seed=min(remaining,key=lambda o:o.name);remaining.remove(seed);group=[seed]
        for a in group:
            for b in sorted(remaining,key=lambda o:o.name):
                if near(a,b):group.append(b);remaining.remove(b)
        groups.append([o.name for o in group])
    for part,names in enumerate(groups,1):
        # Reload per group, preserving source transforms and preventing mutation of other groups.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(src),use_image_search=True)
        bpy.context.view_layer.update()
        meshes=[bpy.data.objects[n] for n in names]
        pts=[o.matrix_world@Vector(p) for o in meshes for p in o.bound_box]
        lo=Vector(tuple(min(p[k] for p in pts) for k in range(3)));hi=Vector(tuple(max(p[k] for p in pts) for k in range(3)))
        dims=(hi-lo)*factor
        if not (.35<=dims.z<=1.5 and .35<=dims.x<=9 and .35<=dims.y<=6):
            print('SKIP non-sofa or ambiguous group',src.name,names,tuple(dims));continue
        world={o:o.matrix_world.copy() for o in meshes}
        tr=Matrix.Translation(Vector((-(lo.x+hi.x)*factor/2,-(lo.y+hi.y)*factor/2,-lo.z*factor)))@Matrix.Scale(factor,4)
        for o in meshes:o.parent=None;o.matrix_world=tr@world[o]
        for o in list(bpy.context.scene.objects):
            if o not in meshes:o.hide_set(True)
        bpy.ops.object.select_all(action='DESELECT')
        for o in meshes:o.select_set(True)
        bpy.context.view_layer.objects.active=meshes[0]
        bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
        if len(meshes)>1:bpy.ops.object.join()
        o=bpy.context.object;o.data.calc_loop_triangles()
        tris=len(o.data.loop_triangles)
        if tris>30000:
            mod=o.modifiers.new('FORMA optimization','DECIMATE');mod.ratio=30000/tris;mod.use_collapse_triangulate=True;bpy.ops.object.modifier_apply(modifier=mod.name)
        o.data.calc_loop_triangles();tris=len(o.data.loop_triangles)
        if not 0<tris<=32000:raise RuntimeError('Triangle budget')
        for img in bpy.data.images:
            if img.source!='FILE' or img.packed_file:continue
            p=pathlib.Path(bpy.path.abspath(img.filepath))
            if not p.is_file():
                found=next((q for q in root.rglob('*') if q.is_file() and q.name.casefold()==p.name.casefold()),None)
                if not found:manifest['missingTextures'].append(src.name+': '+img.name);continue
                img.filepath=str(found)
            try:
                img.reload()
                if max(img.size)>1024:
                    f=1024/max(img.size);img.scale(max(1,round(img.size[0]*f)),max(1,round(img.size[1]*f)))
                img.pack()
            except Exception:manifest['missingTextures'].append(src.name+': '+img.name)
        key=f'maestro-{i:02d}-{part:02d}';file=key+'.glb'
        bpy.ops.export_scene.gltf(filepath=str(out/file),export_format='GLB',use_selection=True,export_yup=True,export_animations=False)
        role='configuration' if 'диван' in src.stem.lower() and len(groups)==1 else 'unverified'
        manifest['modules'].append({'id':key,'file':file,'sourceObject':src.parent.name+(f' · {part}' if len(groups)>1 else ''),'sourceFile':str(src.relative_to(root)),'width':round(dims.x,5),'depth':round(dims.y,5),'height':round(dims.z,5),'triangles':tris,'bytes':(out/file).stat().st_size,'role':role,'connectors':[]})
if not manifest['modules']:raise RuntimeError('No valid Maestro groups')
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=True,indent=2))
print('MAESTRO_EXPORT_OK',len(manifest['modules']),[(m['sourceObject'],m['role']) for m in manifest['modules']])
