import bpy, json, os
from pathlib import Path
from mathutils import Vector
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'renders'; OUT.mkdir(exist_ok=True)
door=os.environ['DOOR_ID']
def aim(o,target):
    o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
def light(name,pos,target,power,size):
    bpy.ops.object.light_add(type='AREA',location=pos)
    o=bpy.context.object;o.name=name;o.data.energy=power;o.data.shape='DISK';o.data.size=size;aim(o,target)
for s in json.loads((ROOT/'scenes'/f'{door}.json').read_text()):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(ROOT/'scenes'/s['file']))
    sc=bpy.context.scene
    sc.render.engine='CYCLES'
    sc.cycles.device='CPU'
    sc.cycles.samples=256
    sc.cycles.use_denoising=True
    sc.cycles.max_bounces=12
    sc.cycles.transmission_bounces=8
    sc.cycles.glossy_bounces=6
    sc.cycles.use_adaptive_sampling=True
    sc.cycles.adaptive_threshold=.018
    sc.render.resolution_x=1600;sc.render.resolution_y=2000;sc.render.resolution_percentage=100
    sc.world=bpy.data.worlds.new('Studio');sc.world.use_nodes=True
    bg=sc.world.node_tree.nodes['Background']
    bg.inputs[0].default_value=(.72,.70,.66,1);bg.inputs[1].default_value=.30
    c=s['center'];h=s['top'];target=(c,-.12,h*.48)
    bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.091))
    o=bpy.context.object;o.name='Studio floor'
    mat=bpy.data.materials.new('Warm grey');mat.use_nodes=True
    bs=mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(.58,.55,.51,1)
    bs.inputs['Roughness'].default_value=.82
    o.data.materials.append(mat)
    light('Key softbox',(c-3,-4,5),target,950,4.0)
    light('Fill softbox',(c+4,-3,3),target,380,3.2)
    light('Rim',(c,3,5),target,720,3.0)
    light('Reflection card',(c+2,-5,2.1),target,110,2.5)
    bpy.ops.object.camera_add(location=(c+2.6,-7.6,h*.5+.85))
    o=bpy.context.object;aim(o,target);o.data.type='ORTHO';o.data.ortho_scale=2*s['scale'];sc.camera=o
    sc.view_settings.view_transform='AgX'
    sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB'
    name=f"{s['id']}_{s['mode']}"
    sc.render.filepath=str(OUT/f'{name}.png')
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/f'{name}.blend'))
    bpy.ops.render.render(write_still=True)
    print('FORMA_RENDER_COMPLETE',name,flush=True)
