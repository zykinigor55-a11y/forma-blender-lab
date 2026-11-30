"""FORMA FLOAT V14 — tailored upholstery panels, Blender pressure solver and Cycles.
All dimensions are metres. Separate components are simulated in isolation, then fitted.
"""
import bpy, math, os, json, random, bmesh
import numpy as np
from PIL import Image
from pathlib import Path
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree

OUT=Path(os.environ.get("FORMA_OUTPUT","output")).resolve()
OUT.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.gravity=(0,0,0)
scene.render.fps=24
scene.frame_start=1
scene.frame_end=36
scene.unit_settings.system='METRIC'
report=[]
parts=[]
def active(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
def material(name,color,roughness):
    m=bpy.data.materials.new(name); m.use_nodes=True; m.diffuse_color=(*color,1)
    p=m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value=(*color,1)
    p.inputs["Roughness"].default_value=roughness
    return m
# Seamless fabric: warped interlaced yarns with band-limited irregularity, not pixel noise.
rng=np.random.default_rng(149)
n=512
yy,xx=np.mgrid[0:n,0:n]/n
def field(k):
    a=rng.normal(size=(n,n)); F=np.fft.fft2(a)
    fy,fx=np.meshgrid(np.fft.fftfreq(n)*n,np.fft.fftfreq(n)*n,indexing='ij')
    v=np.fft.ifft2(F*np.exp(-(fx*fx+fy*fy)/(2*k*k))).real
    return v/(v.std()+1e-8)
warp=field(8)
u=2*np.pi*(76*xx+.11*warp+.045*field(24))
v=2*np.pi*(76*yy+.10*field(9)+.04*field(25))
cross=np.cos(u/2)*np.cos(v/2)
weft=(.5+.5*np.cos(v))**1.5
warp_yarn=(.5+.5*np.cos(u))**1.5
h=(warp_yarn*(.5+.5*cross)+weft*(.5-.5*cross))*.65+.09*field(35)+.08*field(12)
h=(h-h.mean())/(h.std()+1e-8)
rgb=np.clip(np.array([162,151,135])[None,None,:]+h[:,:,None]*4.5+field(5)[:,:,None]*2,0,255).astype('uint8')
Image.fromarray(rgb).save(OUT/"fabric_base.png")
gx=(np.roll(h,-1,1)-np.roll(h,1,1))*.23
gy=(np.roll(h,-1,0)-np.roll(h,1,0))*.23
norm=np.stack([-gx,gy,np.ones_like(h)],axis=-1); norm/=np.linalg.norm(norm,axis=-1,keepdims=True)
Image.fromarray(np.clip((norm*.5+.5)*255,0,255).astype('uint8')).save(OUT/"fabric_normal.png")
fabric=material("FLOAT | natural oat woven upholstery",(.48,.43,.36),.91)
nodes=fabric.node_tree.nodes; links=fabric.node_tree.links; bs=nodes.get("Principled BSDF")
if "Sheen Weight" in bs.inputs: bs.inputs["Sheen Weight"].default_value=.30
if "Sheen Roughness" in bs.inputs: bs.inputs["Sheen Roughness"].default_value=.75
for name,file,noncolor in [("Woven yarn color","fabric_base.png",False),("Woven yarn relief","fabric_normal.png",True)]:
    tex=nodes.new("ShaderNodeTexImage"); tex.label=name
    tex.image=bpy.data.images.load(str(OUT/file)); tex.image.pack()
    tex.extension='REPEAT'
    if noncolor:
        tex.image.colorspace_settings.name='Non-Color'
        node=nodes.new("ShaderNodeNormalMap"); node.inputs["Strength"].default_value=.72
        links.new(tex.outputs["Color"],node.inputs["Color"]); links.new(node.outputs["Normal"],bs.inputs["Normal"])
    else: links.new(tex.outputs["Color"],bs.inputs["Base Color"])
thread=material("Seam | matching oat thread",(.30,.263,.213),.94)
base_mat=material("Concealed graphite support",(.023,.021,.019),.77)
def mesh_obj(name,verts,faces,uvs=None):
    me=bpy.data.meshes.new(name); me.from_pydata(verts,[],faces); me.update()
    # Recalculate normals while preserving input indexing (required for seam projection).
    bm=bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces)); bm.to_mesh(me); bm.free()
    if uvs is not None:
        uv=me.uv_layers.new(name="Fabric UV")
        for p in me.polygons:
            axes=sorted(range(3),key=lambda i:abs(p.normal[i]))[:2]
            # Use the sewn panel's original UV coordinates, independent of pressure.
            axes=uvs[p.index]
            for li in p.loop_indices:
                co=me.vertices[me.loops[li].vertex_index].co
                uv.data[li].uv=(co[axes[0]]/.108,co[axes[1]]/.108)
    ob=bpy.data.objects.new(name,me); scene.collection.objects.link(ob)
    for p in me.polygons: p.use_smooth=True
    return ob
def simulate(ob,pin_weights,pressure,frames=32,soft=False):
    active(ob); scene.frame_set(1)
    init=[v.co.copy() for v in ob.data.vertices]
    pin=ob.vertex_groups.new(name="Tailored seam and support constraints")
    for i,w in enumerate(pin_weights):
        if w>0: pin.add([i],w,'REPLACE')
    c=ob.modifiers.new("Cloth pressure and fabric tension","CLOTH"); s=c.settings
    s.quality=8; s.mass=.22; s.tension_stiffness=16 if soft else 32
    s.compression_stiffness=14 if soft else 28; s.shear_stiffness=10 if soft else 22
    s.bending_stiffness=.12 if soft else .28; s.air_damping=6
    s.vertex_group_mass=pin.name; s.use_pressure=True; s.uniform_pressure_force=pressure
    c.collision_settings.use_self_collision=True
    c.collision_settings.self_distance_min=.0018
    c.point_cache.frame_start=1; c.point_cache.frame_end=frames
    for f in range(1,frames+1):
        scene.frame_set(f); bpy.context.view_layer.update()
    dg=bpy.context.evaluated_depsgraph_get()
    me=bpy.data.meshes.new_from_object(ob.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg)
    assert len(me.vertices)==len(init),ob.name
    motion=max((v.co-init[i]).length for i,v in enumerate(me.vertices))
    assert all(math.isfinite(x) for v in me.vertices for x in v.co),ob.name
    assert .00005<motion<.18,(ob.name,motion)
    name=ob.name
    # Blend actual physical displacement into the tailored pattern, bounded by design tolerances.
    limit=.012 if soft else .006
    strength=.70 if soft else .30
    applied=0
    for i,v in enumerate(me.vertices):
        delta=(v.co-init[i])*strength
        if delta.length>limit: delta.normalize();delta*=limit
        v.co=init[i]+delta
        applied=max(applied,delta.length)
    me.update()
    scene.frame_set(1)
    bpy.data.objects.remove(ob,do_unlink=True)
    ob=bpy.data.objects.new(name,me); scene.collection.objects.link(ob)
    report.append({"part":name,"pressure":pressure,"frames":frames,"max_simulated_displacement_mm":round(motion*1000,3),"applied_displacement_mm":round(applied*1000,3),"raw_vertices":len(me.vertices)})
    return ob
def fit(ob,dims):
    a=[min(v.co[i] for v in ob.data.vertices) for i in range(3)]
    b=[max(v.co[i] for v in ob.data.vertices) for i in range(3)]
    for v in ob.data.vertices:
        for i in range(3): v.co[i]=(v.co[i]-(a[i]+b[i])*.5)*dims[i]/max(b[i]-a[i],1e-9)
    ob.data.update()
def smooth(ob,level=1):
    active(ob); sub=ob.modifiers.new("Surface tailoring subdivision","SUBSURF"); sub.levels=level; sub.render_levels=level
    bpy.ops.object.modifier_apply(modifier=sub.name)
    for p in ob.data.polygons:p.use_smooth=True
def seam(ob,path,name,r=.00075):
    # Interpolate and snap the continuous seam onto the final subdivided mesh.
    bvh=BVHTree.FromObject(ob,bpy.context.evaluated_depsgraph_get())
    points=[]
    for j,p in enumerate(path):
        q=path[(j+1)%len(path)]
        for t in (0,.25,.5,.75):
            hit=bvh.find_nearest(p.lerp(q,t))
            if hit[0] is None: raise RuntimeError(name+" projection failed")
            points.append(hit[0]+hit[1]*r*.18)
    cu=bpy.data.curves.new(name,'CURVE'); cu.dimensions='3D'; cu.bevel_depth=r; cu.bevel_resolution=2
    sp=cu.splines.new('POLY'); sp.points.add(len(points)-1); sp.use_cyclic_u=True
    for p,co in zip(sp.points,points): p.co=(*co,1)
    so=bpy.data.objects.new(name,cu);scene.collection.objects.link(so);so.data.materials.append(thread)
    active(so); bpy.ops.object.convert(target='MESH')
    so=bpy.context.object; so.parent=ob
    for p in so.data.polygons:p.use_smooth=True
    parts.append(so)
def tailored(name,dims,rad,pressure,kind,loc):
    # Six connected, tailored fabric panels with shared perimeter vertices.
    half=np.array(dims)*.5
    N=[max(11,int(d/.036)+1) for d in dims]
    verts=[]; ids={}; pins=[]; faces=[]; uv_axes=[]
    def vertex(k):
        k=tuple(k)
        if k in ids:return ids[k]
        t=np.array([2*k[i]/(N[i]-1)-1 for i in range(3)])
        p=t*half
        r=np.array(rad,dtype=float)
        # Lower edge stays crisp and close to the base; upper edge is padded.
        zblend=np.clip((t[2]+.65)/1.4,0,1)
        r*=.45+.55*zblend
        core=np.maximum(half-r,0)
        q=np.clip(p,-core,core); delta=(p-q)/r
        L=np.linalg.norm(delta)
        nrm=delta/max(L,1e-9)
        q+=nrm*r
        # Full, softly crowned panels; compress gently at the joints.
        crown=(1-t[0]**2)*(1-t[1]**2)
        if kind=='seat':
            q[2]+=.024*crown*max(nrm[2],0)
            q[1]-=.026*(1-t[0]**2)*(1-t[2]**2)*max(-nrm[1],0)
            if loc[0]<0:
                q[2]-=.009*math.exp(-((t[0]+.22)/.48)**2-((t[1]-.60)/.37)**2)*max(nrm[2],0)
        elif kind=='arm':
            q[2]+=.007*crown*max(nrm[2],0)
            q[0]+=.005*(1-t[1]**2)*(1-t[2]**2)*nrm[0]
        else:
            q[1]+=.017*(1-t[0]**2)*(1-t[2]**2)*nrm[1]
        boundary=sum(k[i] in (0,N[i]-1) for i in range(3))
        w=1 if k[2]==0 else (.82 if boundary>=2 else .35)
        # The contact sides are held in shape so there is no artificial black filler.
        if k[0] in (0,N[0]-1) and kind!='arm': w=max(w,.78)
        ids[k]=len(verts); verts.append(tuple(q)); pins.append(w)
        return ids[k]
    for a in range(3):
        b,c=[i for i in range(3) if i!=a]
        for end in (0,N[a]-1):
            for i in range(N[b]-1):
                for j in range(N[c]-1):
                    f=[]
                    for ii,jj in ((i,j),(i+1,j),(i+1,j+1),(i,j+1)):
                        k=[0,0,0];k[a]=end;k[b]=ii;k[c]=jj;f.append(vertex(k))
                    faces.append(f);uv_axes.append((b,c))
    ob=mesh_obj(name,verts,faces,uv_axes)
    # Perimeter of front panel, a continuous actual seam; not floating stitches.
    loop=[(i,0,0) for i in range(N[0])]+[(N[0]-1,0,j) for j in range(1,N[2])]+[(i,0,N[2]-1) for i in range(N[0]-2,-1,-1)]+[(0,0,j) for j in range(N[2]-2,0,-1)]
    ob=simulate(ob,pins,pressure)
    fit(ob,dims)
    path=[ob.data.vertices[ids[k]].co.copy() for k in loop]
    smooth(ob,1); fit(ob,dims)
    ob.data.materials.append(fabric); parts.append(ob)
    seam(ob,path,name+" | stitched front panel",.00065 if kind=='seat' else .0008)
    ob.location=loc
    return ob
def pillow(name,w,h,depth,seed,loc,tilt,lean):
    rng=random.Random(seed); N=39; verts=[]; faces=[]; ids={}; pins=[];uvs=[]
    creases=[(rng.uniform(-.85,.85),rng.uniform(.035,.075),rng.uniform(.0015,.004)) for _ in range(7)]
    def vtx(i,j,side):
        edge=i in (0,N-1) or j in (0,N-1)
        key=(i,j,0 if edge else side)
        if key in ids:return ids[key]
        u=2*i/(N-1)-1;v=2*j/(N-1)-1
        # Cut cloth pattern, gently drawn sides and slightly uneven stuffed corners.
        x=w*.5*u*(1-.035*(1-v*v))+.008*v*(1-u*u)
        y=h*.5*v*(1-.045*(1-u*u))+.003*math.sin(3.2*u)
        envelope=max(0,(1-u*u)*(1-v*v))**.43
        z=side*depth*.48*envelope*(1+.08*u+.035*v)
        if not edge:
            # Local tension creases radiate inward from bottom/side seams.
            for center,sw,amp in creases:
                t=1+v
                fade=(1-math.exp(-t/.025))*math.exp(-t/.18)
                z+=side*amp*fade*math.exp(-((u-center-.18*t)/sw)**2)*math.cos(22*(u-center-.18*t))
        ids[key]=len(verts);verts.append((x,y,z))
        pins.append(.80 if edge else .08)
        return ids[key]
    for side in (1,-1):
        for i in range(N-1):
            for j in range(N-1):
                f=[vtx(i,j,side),vtx(i+1,j,side),vtx(i+1,j+1,side),vtx(i,j+1,side)]
                faces.append(f if side==1 else f[::-1]);uvs.append((0,1))
    ob=mesh_obj(name,verts,faces,uvs)
    ob=simulate(ob,pins,30,36,True)
    fit(ob,(w,h,depth))
    loop=[(i,0,0) for i in range(N)]+[(N-1,j,0) for j in range(1,N)]+[(i,N-1,0) for i in range(N-2,-1,-1)]+[(0,j,0) for j in range(N-2,0,-1)]
    path=[ob.data.vertices[ids[k]].co.copy() for k in loop]
    smooth(ob,1);fit(ob,(w,h,depth))
    ob.data.materials.append(fabric);parts.append(ob)
    seam(ob,path,name+" | sewn edge",.00075)
    ob.rotation_euler=Euler((math.radians(tilt),math.radians(lean),0),'XYZ')
    ob.location=loc
    bpy.context.view_layer.update()
    seat=bpy.data.objects["Seat module 1"]
    back=bpy.data.objects["Full-height back module 1"]
    def hit_world(target,origin,direction):
        inv=target.matrix_world.inverted()
        ok,point,normal,idx=target.ray_cast(inv@Vector(origin),inv.to_3x3()@Vector(direction))
        return target.matrix_world@point if ok else None
    coords=[ob.matrix_world@v.co for v in ob.data.vertices]
    ob.location.x+=max(0,-1.195-min(v.x for v in coords))
    bpy.context.view_layer.update()
    # Fit to backrest or neighboring pillow using the actual baked geometry.
    targets=[back]
    if "front" in name: targets.append(bpy.data.objects["Left rear loose pillow"])
    gaps=[]
    for target in targets:
        for v in ob.data.vertices:
            p=ob.matrix_world@v.co
            if p.z>.47 and p.z<.85:
                q=hit_world(target,(p.x,-1,p.z),(0,1,0))
                if q is not None:gaps.append(q.y-p.y)
    if gaps:ob.location.y+=min(gaps)-.002
    bpy.context.view_layer.update()
    coords=[ob.matrix_world@v.co for v in ob.data.vertices]
    low=min(v.z for v in coords)
    gaps=[]
    for p in coords:
        if p.z>low+.065:continue
        q=hit_world(seat,(p.x,p.y,2),(0,0,-1))
        if q is not None:gaps.append(p.z-q.z)
    if not gaps:raise RuntimeError(name+" has no seat beneath lower edge")
    ob.location.z-=min(gaps)+.0015
    bpy.context.view_layer.update()
    report.append({"contact_part":name,"seat_contact_target_mm":-1.5,"placement":"raycast against baked seat and back/neighbor; local compression approximation"})
    return ob
def base():
    bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,.008))
    ob=bpy.context.object;ob.name="Recessed continuous support";ob.dimensions=(2.99,.865,.016)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    bevel=ob.modifiers.new("Soft plinth edge","BEVEL");bevel.width=.005;bevel.segments=3
    bpy.ops.object.modifier_apply(modifier=bevel.name);ob.data.materials.append(base_mat);parts.append(ob)
base()
W,D,H=3.15,1.05,.760
arm=.36;g=.002
sw=(W-2*arm-g)/2
for i,sgn in enumerate((-1,1)):
    x=sgn*(sw+g)/2
    tailored("Seat module "+str(i+1),(sw,.765,.429),(.038,.125,.114),8,"seat",(x,-.1425,.2305))
    tailored("Full-height back module "+str(i+1),(sw,.285,.744),(.040,.064,.067),7,"back",(x,.3825,.388))
for i,sgn in enumerate((-1,1)):
    tailored("Armrest "+str(i+1),(arm,1.05,.619),(.077,.095,.090),7,"arm",(sgn*(W-arm)/2,0,.3255))
pillow("Left rear loose pillow",.455,.395,.19,31,(-.94,.035,.64),66,-5)
pillow("Left front loose pillow",.42,.375,.175,67,(-.65,-.085,.63),65,-9)
bpy.context.view_layer.update()
# Validate evaluated mesh topology for all upholstery parts.
for ob in parts:
    if ob.type!='MESH':raise RuntimeError("Nonmesh "+ob.name)
    bm=bmesh.new();bm.from_mesh(ob.data)
    bad=sum(not e.is_manifold for e in bm.edges)
    bm.free()
    if bad: raise RuntimeError((ob.name,"nonmanifold edges",bad))
    assert all(math.isfinite(x) for v in ob.data.vertices for x in v.co)
bpy.ops.object.select_all(action='DESELECT')
for ob in parts:ob.select_set(True)
bpy.context.view_layer.objects.active=parts[0]
bpy.ops.export_scene.gltf(filepath=str(OUT/"FORMA_FLOAT_V14.glb"),export_format='GLB',use_selection=True)
# Studio render from the exact exported geometry. Floor is not part of the GLB.
floor_mat=material("Studio warm neutral",(.55,.52,.47),.85)
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.002))
bpy.context.object.data.materials.append(floor_mat)
def aim(o,p):o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
for loc,power,size,point in [((-3,-4,3),720,2.5,(0,0,.35)),((3,-2,2.8),160,3.0,(0,0,.4)),((0,3,4),300,3.0,(0,0,.3))]:
    bpy.ops.object.light_add(type='AREA',location=loc)
    l=bpy.context.object;l.data.energy=power;l.data.shape='DISK';l.data.size=size;aim(l,point)
world=bpy.data.worlds.new("Warm studio");scene.world=world;world.use_nodes=True
world.node_tree.nodes["Background"].inputs[0].default_value=(.7,.68,.64,1)
world.node_tree.nodes["Background"].inputs[1].default_value=.16
bpy.ops.object.camera_add();cam=bpy.context.object;scene.camera=cam;cam.data.type='ORTHO'
scene.render.engine='CYCLES';scene.cycles.samples=96;scene.cycles.use_denoising=False
for layer in scene.view_layers:
    if hasattr(layer.cycles,"use_denoising"):layer.cycles.use_denoising=False
scene.render.image_settings.file_format='PNG';scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX'
scene.view_settings.exposure=-.35
views=[("perspective",(4.1,-7.5,1.95),(0,0,.4),3.9,1400,900),("front",(0,-8,.41),(0,0,.41),3.55,1500,650),("side",(8,0,.42),(0,0,.42),1.35,1000,800),("detail",(-2.1,-3.1,1.55),(-.96,-.15,.53),1.30,1200,900)]
cam.location=views[0][1];aim(cam,views[0][2]);cam.data.ortho_scale=views[0][3]
scene.render.resolution_x=1400;scene.render.resolution_y=900
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"FORMA_FLOAT_V14.blend"))
tri=sum(len(p.vertices)-2 for ob in parts for p in ob.data.polygons)
(OUT/"report.json").write_text(json.dumps({"blender":bpy.app.version_string,"target_body_dimensions_mm":[3150,1050,760],"mesh_parts":len(parts),"triangles":tri,"simulation":report,"method":"Bounded physical deformation blended with authored upholstery geometry, fitted dimensions, subdivision, continuous projected seams and ray-tested cushion placement. Not a coupled whole-sofa collision simulation.","material":"Packed generated woven color and normal maps"},indent=2))
for name,position,target,scale,rx,ry in views:
    cam.location=position;aim(cam,target);cam.data.ortho_scale=scale
    scene.render.resolution_x=rx;scene.render.resolution_y=ry
    scene.render.filepath=str(OUT/(name+".png"))
    bpy.ops.render.render(write_still=True)
print("FORMA_FLOAT_V14_OK",tri)
