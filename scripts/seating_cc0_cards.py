import bpy, os, json, math, traceback, hashlib
import numpy as np
from pathlib import Path
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(os.environ['FORMA_OUTPUT']).resolve()
for f in ('models','cards','review'): (ROOT/f).mkdir(exist_ok=True,parents=True)
rows=json.loads((ROOT/'intake.json').read_text())
def bbox(obs):
    bpy.context.view_layer.update()
    pts=np.array([tuple(o.matrix_world@Vector(v)) for o in obs for v in o.bound_box])
    if not len(pts) or not np.isfinite(pts).all():raise ValueError('Invalid bounds')
    return pts.min(0),pts.max(0)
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

def inspect_render(r):
    key=r['id'];bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=r['file'])
    obs=[o for o in bpy.context.scene.objects if o.type=='MESH' and len(o.data.polygons)]
    if not obs:raise ValueError('Empty geometry')
    original_lo,original_hi=bbox(obs); original_size=original_hi-original_lo
    if min(original_size)<.005:raise ValueError('Collapsed bounds')
    # Keep authors' actual textures and PBR maps, never tint all materials indiscriminately.
    # Bake hierarchy transforms into each mesh so the floor-centred origin exports correctly.
    for o in obs:
        mw=o.matrix_world.copy();o.parent=None;o.data=o.data.copy();o.data.transform(mw);o.matrix_world.identity()
    bpy.context.view_layer.update()
    lo,hi=bbox(obs)
    factor=r.get('estimated_height',float(hi[2]-lo[2]))/max(float(hi[2]-lo[2]),1e-8)
    center=(lo+hi)/2;center[2]=lo[2]
    for o in obs:
        for v in o.data.vertices:v.co=(v.co-Vector(center))*factor
        o.data.update()
    bpy.context.view_layer.update()
    lo,hi=bbox(obs)
    mats={m for o in obs for m in o.data.materials if m}
    warnings=[]
    tris=0;bad=0;without_uv=0
    for o in obs:
        o.data.calc_loop_triangles();tris+=len(o.data.loop_triangles)
        if not o.data.uv_layers:without_uv+=1
        for p in o.data.polygons:
            if p.area<1e-12:bad+=1
    textures={n.image for m in mats if m.use_nodes for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image}
    if bad:warnings.append(str(bad)+' degenerate faces')
    if without_uv:warnings.append(str(without_uv)+' meshes without UV')
    if len(mats)<=1:warnings.append('Single material: independent upholstery/wood replacement not established')
    if tris>100000:warnings.append('Over 100k triangles: optimization needed for tablet')
    if 'estimated_height' in r:warnings.append('Mint source scale adjusted using approximate target height, needs dimensional review')
    if not .35<=float(hi[2]-lo[2])<=1.55:warnings.append('Unusual height: verify units')
    if not textures:warnings.append('No image textures')
    r.update(original_dimensions_m=list(map(float,original_size)),dimensions_m=list(map(float,hi-lo)),triangles=tris,meshes=len(obs),materials=len(mats),textures=len(textures),warnings=warnings)
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:o.select_set(True)
    bpy.context.view_layer.objects.active=obs[0]
    # Re-export as a self-contained GLB, preserve original normals and texture maps.
    dest=ROOT/'models'/(key+'.glb')
    bpy.ops.export_scene.gltf(filepath=str(dest),export_format='GLB',use_selection=True,export_tangents=True)
    r['glb_bytes']=dest.stat().st_size
    if r['glb_bytes']>12*1024*1024:warnings.append('GLB over 12 MiB: optimize before embedding')
    scene,cam,t,scale=setup_studio(lo,hi)
    # A physical shadow catcher plus neutral colour management. No generated pictures.
    scene.render.filepath=str(ROOT/'cards'/(key+'.png'));bpy.ops.render.render(write_still=True)
    im=Image.open(ROOT/'cards'/(key+'.png')).convert('RGBA')
    if im.getchannel('A').getextrema()[1]==0:raise ValueError('Empty render')
    for theme,bg in [('light',(239,237,232)),('dark',(46,45,43))]:
        c=Image.new('RGBA',im.size,(*bg,255));c.alpha_composite(im);c.convert('RGB').resize((512,512),Image.Resampling.LANCZOS).save(ROOT/'cards'/(key+'_'+theme+'.webp'),quality=91)
    # second camera checks backside and geometry, lower resolution
    scene.render.resolution_x=512;scene.render.resolution_y=512;scene.cycles.samples=24
    cam.location=t+Vector((-2.5,4,1.8))*scale;aim(cam,t)
    scene.render.filepath=str(ROOT/'review'/(key+'_rear.png'));bpy.ops.render.render(write_still=True)
    r.update(status='rendered',card='cards/'+key+'.png',model='models/'+key+'.glb',review='visual review pending')
    print('RENDERED',key,tris,len(mats),warnings,flush=True)
for r in rows:
    if r['status']=='downloaded':
        try:inspect_render(r)
        except Exception as e:r.update(status='render_failed',error=str(e));traceback.print_exc()
    (ROOT/'catalog.json').write_text(json.dumps(rows,indent=2))
# Contact sheet showing failures as text, not replacement photos.
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
board=Image.new('RGB',(1500,150+560*math.ceil(len(rows)/3)),(239,237,232));d=ImageDraw.Draw(board)
d.text((25,15),'FORMA / CC0 SEATING REVIEW',font=ImageFont.truetype(font,35),fill='#292824')
for i,r in enumerate(rows):
    x=12+(i%3)*496;y=90+(i//3)*560
    p=ROOT/'cards'/(r['id']+'_light.webp')
    if p.exists():
        im=Image.open(p);im.thumbnail((475,475));board.paste(im,(x,y))
    else:d.text((x+15,y+180),r['status'],font=ImageFont.truetype(font,24),fill='#953c34')
    label=r['id'].replace('_',' ').replace('-',' ')
    d.text((x+8,y+478),label[:38],font=ImageFont.truetype(font,18),fill='#292824')
    d.text((x+8,y+505),str(r.get('triangles','—'))+' triangles / '+r['source'],font=ImageFont.truetype(font,17),fill='#645e57')
board.save(ROOT/'PREVIEW.jpg',quality=92)
print('RENDERED TOTAL',sum(r['status']=='rendered' for r in rows),'/',len(rows),flush=True)
