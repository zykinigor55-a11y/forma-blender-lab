import bpy, math, json, os
from pathlib import Path
from mathutils import Vector
import bmesh
out=Path(os.environ.get("FORMA_OUTPUT","output")).resolve()
out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.gravity=(0,0,0)
scene.frame_start=1
scene.frame_end=30
# Closed, sewn two-panel shell with a pinned perimeter.
N=33
verts=[]; faces=[]; ids={}
def vertex(i,j,side):
    edge=i in (0,N-1) or j in (0,N-1)
    k=(i,j,0 if edge else side)
    if k not in ids:
        u=2*i/(N-1)-1; v=2*j/(N-1)-1
        x=.255*u*(1-.035*v*v); y=.235*v*(1-.035*u*u)
        z=side*.055*max(0,(1-u*u)*(1-v*v))**.7
        ids[k]=len(verts); verts.append((x,y,z))
    return ids[k]
for side in (1,-1):
    for i in range(N-1):
        for j in range(N-1):
            f=[vertex(i,j,side),vertex(i+1,j,side),vertex(i+1,j+1,side),vertex(i,j+1,side)]
            faces.append(f if side==1 else f[::-1])
mesh=bpy.data.meshes.new("Fabric panels"); mesh.from_pydata(verts,[],faces); mesh.update()
# Remove duplicate coincident boundary corners in corner quads if necessary.
bm=bmesh.new(); bm.from_mesh(mesh); bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces)); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new("FLOAT pressure cloth",mesh); scene.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj; obj.select_set(True)
pin=obj.vertex_groups.new(name="Sewn perimeter")
pin.add([idx for (i,j,s),idx in ids.items() if s==0],1.0,'REPLACE')
cloth=obj.modifiers.new("Physical cloth pressure","CLOTH")
s=cloth.settings
s.quality=8; s.mass=.22
s.tension_stiffness=18; s.compression_stiffness=18; s.shear_stiffness=12; s.bending_stiffness=.15
s.vertex_group_mass=pin.name; s.use_pressure=True; s.uniform_pressure_force=4
cloth.collision_settings.use_self_collision=True
cloth.collision_settings.self_distance_min=.002
cloth.point_cache.frame_start=1; cloth.point_cache.frame_end=30
scene.frame_set(1)
initial=[v.co.copy() for v in mesh.vertices]
for f in range(1,31):
    scene.frame_set(f); bpy.context.view_layer.update()
dg=bpy.context.evaluated_depsgraph_get()
ev=obj.evaluated_get(dg)
baked=bpy.data.meshes.new_from_object(ev,preserve_all_data_layers=True,depsgraph=dg)
positions=[tuple(v.co) for v in baked.vertices]
assert all(math.isfinite(x) for p in positions for x in p)
extent=[max(p[i] for p in positions)-min(p[i] for p in positions) for i in range(3)]
motion=max((v.co-initial[i]).length for i,v in enumerate(baked.vertices))
assert .40<extent[0]<.65 and .38<extent[1]<.60 and .04<extent[2]<.40,extent
assert motion>0.0001, "Cloth mesh did not deform"
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(out/"cloth_simulation.blend"))
bpy.data.objects.remove(obj,do_unlink=True)
p=bpy.data.objects.new("Baked pressure cushion",baked); scene.collection.objects.link(p)
for poly in baked.polygons: poly.use_smooth=True
mat=bpy.data.materials.new("Warm woven textile"); mat.diffuse_color=(.58,.51,.42,1); mat.use_nodes=True
nodes=mat.node_tree.nodes; links=mat.node_tree.links
bs=nodes.get("Principled BSDF"); bs.inputs["Base Color"].default_value=(.58,.51,.42,1); bs.inputs["Roughness"].default_value=.87
noise=nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value=220; noise.inputs["Detail"].default_value=2
coord=nodes.new("ShaderNodeTexCoord"); links.new(coord.outputs["Object"],noise.inputs["Vector"])
bump=nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value=.22; bump.inputs["Distance"].default_value=.001
links.new(noise.outputs["Fac"],bump.inputs["Height"]); links.new(bump.outputs["Normal"],bs.inputs["Normal"])
p.data.materials.append(mat)
bpy.ops.object.select_all(action='DESELECT'); p.select_set(True); bpy.context.view_layer.objects.active=p
bpy.ops.export_scene.gltf(filepath=str(out/"cushion.glb"),export_format="GLB",use_selection=True)
def aim(o,point): o.rotation_euler=(Vector(point)-o.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(location=(.65,-.95,1.0)); cam=bpy.context.object; aim(cam,(0,0,0)); cam.data.type='ORTHO'; cam.data.ortho_scale=.78; scene.camera=cam
for loc,power,size in [((-.5,-.5,1),110,.8),((.6,.3,.8),70,.7)]:
    bpy.ops.object.light_add(type='AREA',location=loc); l=bpy.context.object; l.data.energy=power; l.data.shape='DISK'; l.data.size=size; aim(l,(0,0,0))
world=bpy.data.worlds.new("Studio"); scene.world=world; world.use_nodes=True; world.node_tree.nodes["Background"].inputs[0].default_value=(.45,.45,.45,1); world.node_tree.nodes["Background"].inputs[1].default_value=.45
scene.render.engine="CYCLES"; scene.cycles.samples=96
# Ubuntu Blender is built without OpenImageDenoise.
scene.cycles.use_denoising=False
for layer in scene.view_layers:
    if hasattr(layer.cycles,"use_denoising"):
        layer.cycles.use_denoising=False
scene.render.resolution_x=800; scene.render.resolution_y=600; scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'; scene.render.filepath=str(out/"cushion.png")
bpy.ops.wm.save_as_mainfile(filepath=str(out/"cushion_studio.blend"))
(out/"report.json").write_text(json.dumps({"blender":bpy.app.version_string,"frame":30,"pressure":4,"dimensions_m":extent,"max_deformation_m":motion,"vertices":len(baked.vertices),"faces":len(baked.polygons),"note":"Physical pressure prototype; procedural preview material, not production PBR"},indent=2))
bpy.ops.render.render(write_still=True)
print("FORMA_CLOTH_TEST_OK",extent,motion)
