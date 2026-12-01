"""FORMA FLOAT V17 — tailored upholstery panels, Blender pressure solver and Cycles.
Metres. Controlled body, sequential free gravity cloth pillows with collision.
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
n=1024
yy,xx=np.mgrid[0:n,0:n]/n
def field(k):
    a=rng.normal(size=(n,n)); F=np.fft.fft2(a)
    fy,fx=np.meshgrid(np.fft.fftfreq(n)*n,np.fft.fftfreq(n)*n,indexing='ij')
    v=np.fft.ifft2(F*np.exp(-(fx*fx+fy*fy)/(2*k*k))).real
    return v/(v.std()+1e-8)
warp=field(8)
u=2*np.pi*(64*xx+.23*warp+.09*field(24))
v=2*np.pi*(64*yy+.22*field(9)+.08*field(25))
cross=np.cos(u/2)*np.cos(v/2)
weft=(.5+.5*np.cos(v))**1.5
warp_yarn=(.5+.5*np.cos(u))**1.5
# Irregular loop yarn: a woven carrier plus a non-periodic small-scale loop relief.
loop=field(61)
loops=np.exp(-((loop-.20)/.32)**2)
h=(warp_yarn*(.5+.5*cross)+weft*(.5-.5*cross))*.28+.53*loops+.075*field(115)+.055*field(26)
h=(h-h.mean())/(h.std()+1e-8)
rgb=np.clip(np.array([158,148,134])[None,None,:]+h[:,:,None]*8.5+field(8)[:,:,None]*4,0,255).astype('uint8')
Image.fromarray(rgb).save(OUT/"fabric_base.png")
gx=(np.roll(h,-1,1)-np.roll(h,1,1))*1.15
gy=(np.roll(h,-1,0)-np.roll(h,1,0))*1.15
norm=np.stack([-gx,gy,np.ones_like(h)],axis=-1); norm/=np.linalg.norm(norm,axis=-1,keepdims=True)
Image.fromarray(np.clip((norm*.5+.5)*255,0,255).astype('uint8')).save(OUT/"fabric_normal.png")
fabric=material("FLOAT | natural oat woven upholstery",(.48,.43,.36),.87)
nodes=fabric.node_tree.nodes; links=fabric.node_tree.links; bs=nodes.get("Principled BSDF")
if "Sheen Weight" in bs.inputs: bs.inputs["Sheen Weight"].default_value=.24
if "Sheen Roughness" in bs.inputs: bs.inputs["Sheen Roughness"].default_value=.75
for name,file,noncolor in [("Woven yarn color","fabric_base.png",False),("Woven yarn relief","fabric_normal.png",True)]:
    tex=nodes.new("ShaderNodeTexImage"); tex.label=name
    tex.image=bpy.data.images.load(str(OUT/file)); tex.image.pack()
    tex.extension='REPEAT'
    if noncolor:
        tex.image.colorspace_settings.name='Non-Color'
        node=nodes.new("ShaderNodeNormalMap"); node.inputs["Strength"].default_value=1.25
        links.new(tex.outputs["Color"],node.inputs["Color"]); links.new(node.outputs["Normal"],bs.inputs["Normal"])
    else: links.new(tex.outputs["Color"],bs.inputs["Base Color"])
thread=material("Seam | matching oat thread",(.245,.212,.173),.92)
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
                uv.data[li].uv=(co[axes[0]]/.176,co[axes[1]]/.176)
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
            points.append(hit[0]-hit[1]*r*.47)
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
    N=[max(15,int(d/.027)+1) for d in dims]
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
            q[2]+=.043*crown*max(nrm[2],0)
            q[1]-=.046*(1-t[0]**2)*(1-t[2]**2)*max(-nrm[1],0)
            if loc[0]<0:
                q[2]-=.009*math.exp(-((t[0]+.22)/.48)**2-((t[1]-.60)/.37)**2)*max(nrm[2],0)
        elif kind=='arm':
            q[2]+=.012*crown*max(nrm[2],0)
            q[0]+=.014*(1-t[1]**2)*(1-t[2]**2)*nrm[0]
        else:
            q[1]+=.043*(1-t[0]**2)*(1-t[2]**2)*nrm[1]
        # A shallow crease across the front panel perimeter, modelled in the shell.
        # This produces the compression of the stitched panels, not a painted line.
        if kind=='arm' or kind=='seat':
            dist=abs(t[1]+1)
            edge=max(abs(t[0]),abs(t[2]))
            groove=.0021*math.exp(-(dist/.085)**2-((edge-1.0)/.085)**2)
            q-=groove*nrm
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
    seam(ob,path,name+" | stitched front panel",.00048 if kind=='seat' else .00058)
    ob.location=loc
    return ob
def enable_collision(ob):
    active(ob)
    if not any(m.type=='COLLISION' for m in ob.modifiers):
        ob.modifiers.new("Upholstery contact surface","COLLISION")
    ob.collision.thickness_outer=.0018
    ob.collision.thickness_inner=.001
    ob.collision.cloth_friction=12
    bpy.context.view_layer.update()

def pillow(name,w,h,depth,seed,loc,tilt,lean):
    # Cut and stitch two cloth panels, preserving the continuous sewn edge.
    rng=random.Random(seed); N=39; verts=[]; faces=[]; ids={}; uvs=[]
    creases=[(rng.uniform(-.82,.82),rng.uniform(.035,.085),rng.uniform(.0015,.0045)) for _ in range(10)]
    def vtx(i,j,side):
        edge=i in (0,N-1) or j in (0,N-1)
        key=(i,j,0 if edge else side)
        if key in ids:return ids[key]
        u=2*i/(N-1)-1; v=2*j/(N-1)-1
        x=w*.5*u*(1-.020*(1-v*v))+.005*v*(1-u*u)
        y=h*.5*v*(1-.024*(1-u*u))+.004*math.sin(3.2*u)
        env=max(0,(1-u*u)*(1-v*v))**.50
        z=side*depth*.5*env*(1+.045*u+.045*v)
        if not edge:
            for center,sw,amp in creases:
                t=1+v
                fade=(1-math.exp(-t/.035))*math.exp(-t/.19)
                z+=side*amp*fade*math.exp(-((u-center-.15*t)/sw)**2)*math.cos(18*(u-center-.15*t))
            # Short irregular tension folds close to the sewn lateral edges.
            for k in range(4):
                for sign in (-1,1):
                    a=1-sign*u
                    center=-.70+k*.35+.055*math.sin(seed+k*3.1+sign)
                    width=.035+.012*(k%3)
                    wave=(1-math.exp(-a/.035))*math.exp(-a/.16)
                    q=(v-center-.18*a*sign)/width
                    z+=side*.0032*wave*(.6*math.exp(-(q-1)**2)-math.exp(-q*q))
        ids[key]=len(verts);verts.append((x,y,z))
        return ids[key]
    for side in (1,-1):
        for i in range(N-1):
            for j in range(N-1):
                f=[vtx(i,j,side),vtx(i+1,j,side),vtx(i+1,j+1,side),vtx(i,j+1,side)]
                faces.append(f if side==1 else f[::-1]);uvs.append((0,1))
    ob=mesh_obj(name,verts,faces,uvs)
    ob.rotation_euler=Euler((math.radians(tilt),math.radians(lean),0),'XYZ')
    ob.location=loc
    scene.frame_set(1)
    bpy.context.view_layer.update()
    seat=bpy.data.objects["Seat module 1"]
    back=bpy.data.objects["Full-height back module 1"]
    arm=bpy.data.objects["Armrest 1"]
    targets=[back]
    if "front" in name: targets.append(bpy.data.objects["Left rear loose pillow"])
    colliders=[seat,back,arm]+targets[1:]
    for c in colliders:enable_collision(c)
    def hit_world(target,origin,direction):
        inv=target.matrix_world.inverted()
        ok,point,normal,idx=target.ray_cast(inv@Vector(origin),inv.to_3x3()@Vector(direction))
        return target.matrix_world@point if ok else None
    coords=[ob.matrix_world@v.co for v in ob.data.vertices]
    ob.location.x+=max(0,-1.193-min(v.x for v in coords))
    bpy.context.view_layer.update()
    # Start near the intended resting orientation, with clearance, before release.
    gaps=[]
    for target in targets:
        for v in ob.data.vertices:
            p=ob.matrix_world@v.co
            if p.z>.46 and p.z<.85:
                q=hit_world(target,(p.x,-1,p.z),(0,1,0))
                if q is not None:gaps.append(q.y-p.y)
    if gaps: ob.location.y+=min(gaps)-.014
    bpy.context.view_layer.update()
    coords=[ob.matrix_world@v.co for v in ob.data.vertices]
    low=min(v.z for v in coords)
    gaps=[]
    for p in coords:
        if p.z>low+.075:continue
        q=hit_world(seat,(p.x,p.y,2),(0,0,-1))
        if q is not None:gaps.append(p.z-q.z)
    if not gaps:raise RuntimeError(name+" no initial seat surface")
    ob.location.z+=.026-min(gaps)
    bpy.context.view_layer.update()
    # Apply rigid transform before solving so cached coordinates are in world metres.
    active(ob); bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    initial=np.array([tuple(v.co) for v in ob.data.vertices])
    bm=bmesh.new();bm.from_mesh(ob.data);initial_volume=abs(bm.calc_volume(signed=True));bm.free()
    assert initial_volume>.001
    scene.gravity=(0,0,-9.81)
    scene.frame_end=72
    cloth=ob.modifiers.new("Free falling sewn shell | gravity pressure collision","CLOTH")
    st=cloth.settings
    st.quality=12; st.mass=.060
    st.tension_stiffness=32;st.compression_stiffness=26;st.shear_stiffness=20;st.bending_stiffness=.22
    st.air_damping=7;st.use_pressure=True;st.uniform_pressure_force=22
    if hasattr(st,"use_pressure_volume") and hasattr(st,"target_volume"):
        st.use_pressure_volume=True;st.target_volume=initial_volume
    # Blender internal springs approximate elastic support between opposing cloth panels.
    internal={}
    for key,value in {"use_internal_springs":True,"internal_spring_max_length":.30,"internal_spring_max_diversion":.65,"internal_spring_normal_check":True,"internal_tension_stiffness":25.0,"internal_compression_stiffness":45.0,"internal_tension_stiffness_max":35.0,"internal_compression_stiffness_max":55.0}.items():
        if hasattr(st,key):
            try:
                setattr(st,key,value);internal[key]=getattr(st,key)
            except (TypeError,ValueError):pass
    cs=cloth.collision_settings
    cs.use_collision=True;cs.distance_min=.0025;cs.collision_quality=5
    cs.use_self_collision=True;cs.self_distance_min=.0015
    cloth.point_cache.frame_start=1;cloth.point_cache.frame_end=72
    best=None; previous=None
    # Vectorized signed volume from fixed oriented triangle topology.
    ob.data.calc_loop_triangles()
    tri_idx=np.array([tuple(t.vertices) for t in ob.data.loop_triangles],dtype=int)
    def volume(co):
        c=co-co.mean(axis=0)
        return abs(float(np.einsum("ij,ij->i",c[tri_idx[:,0]],np.cross(c[tri_idx[:,1]],c[tri_idx[:,2]])).sum()/6))
    v0=volume(initial)
    rejected={"volume":0,"penetration":0,"contact":0}
    # Evaluate physical snapshots and choose a seated, non-collapsed frame.
    for fr in range(1,73):
        scene.frame_set(fr);bpy.context.view_layer.update()
        if fr<12 or fr%4:continue
        dg=bpy.context.evaluated_depsgraph_get()
        ev=ob.evaluated_get(dg)
        co=np.array([tuple(v.co) for v in ev.data.vertices])
        if co.shape!=initial.shape or not np.isfinite(co).all():continue
        vr=volume(co)/max(v0,1e-9)
        if not .76<=vr<=1.40:
            rejected["volume"]+=1;continue
        extent=np.ptp(co,axis=0); low=co[:,2].min()
        speed=float(np.linalg.norm(co-previous,axis=1).mean()) if previous is not None else .04
        previous=co.copy()
        if extent[0]>.85 or extent[1]>.70 or extent[2]<.19 or extent[2]>.65:continue
        gaps=[]
        for p in co[co[:,2]<low+.05][::2]:
            q=hit_world(seat,(p[0],p[1],2),(0,0,-1))
            if q is not None:gaps.append(p[2]-q.z)
        if not gaps:continue
        gap=float(min(gaps))
        # Evaluate overlap against visible supporting surfaces, independent of collision settings.
        penetration=0.0
        for p in co[::9]:
            if p[2]<.45:
                q=hit_world(seat,(p[0],p[1],2),(0,0,-1))
                if q is not None:penetration=max(penetration,float(q.z-p[2]))
            if p[2]>.47:
                q=hit_world(back,(p[0],-1,p[2]),(0,1,0))
                if q is not None:penetration=max(penetration,float(p[1]-q.y))
            if p[2]<.635:
                q=hit_world(arm,(0,p[1],p[2]),(-1,0,0))
                if q is not None:penetration=max(penetration,float(q.x-p[0]))
            if "front" in name and p[2]>.47:
                q=hit_world(targets[-1],(p[0],-1,p[2]),(0,1,0))
                if q is not None:penetration=max(penetration,float(p[1]-q.y))
        if penetration>.009:
            rejected["penetration"]+=1;continue
        if not -.006<=gap<=.014:
            rejected["contact"]+=1;continue
        score=abs(gap-.0025)*5+penetration*8+speed*.6+abs(extent[2]-(h*.88))*.24+abs(vr-1)*.12
        if best is None or score<best[0]:
            best=(score,fr,co.copy(),gap,penetration,speed,extent.tolist())
    mode="cloth_pressure_internal_springs"
    if best is None:
        # A failed dynamic solve must never export a collapsed pillow. Use the intact sewn
        # pattern and compute a static contact fit. Explicitly distinguish it in the report.
        # This fallback is not advertised as a successful physical drop.
        mode="static_contact_fallback"
        coords=initial.copy()
        # lower until the lowest part of the sewn shell contacts the actual seat
        # and move forward if the back or first cushion overlaps the shell.
        for iteration in range(3):
            backgaps=[]
            for target in targets:
                for p in coords[::2]:
                    q=hit_world(target,(p[0],-1,p[2]),(0,1,0))
                    if q is not None:backgaps.append(q.y-p[1])
            if backgaps and min(backgaps)<.002:coords[:,1]+=min(backgaps)-.003
            low=coords[:,2].min();seatgaps=[]
            for p in coords[coords[:,2]<low+.08]:
                q=hit_world(seat,(p[0],p[1],2),(0,0,-1))
                if q is not None:seatgaps.append(p[2]-q.z)
            if not seatgaps:raise RuntimeError(name+" no static support")
            coords[:,2]+=.001-min(seatgaps)
        gap=.001;penetration=0.;speed=0.;fr=0;extent=np.ptp(coords,axis=0).tolist()
        print("FLOAT_PILLOW_STATIC_FALLBACK",name,rejected,flush=True)
    else:
        score,fr,coords,gap,penetration,speed,extent=best
    displacement=float(np.linalg.norm(coords-initial,axis=1).max())
    fall=float(initial[:,2].mean()-coords[:,2].mean())
    # Retain accepted physical frame or the explicitly recorded static fallback.
    scene.frame_set(1)
    me=ob.data.copy()
    for v,p in zip(me.vertices,coords):v.co=p
    me.update()
    bpy.data.objects.remove(ob,do_unlink=True)
    ob=bpy.data.objects.new(name,me);scene.collection.objects.link(ob)
    loop=[(i,0,0) for i in range(N)]+[(N-1,j,0) for j in range(1,N)]+[(i,N-1,0) for i in range(N-2,-1,-1)]+[(0,j,0) for j in range(N-2,0,-1)]
    path=[ob.data.vertices[ids[k]].co.copy() for k in loop]
    smooth(ob,1)
    ob.data.materials.append(fabric);parts.append(ob)
    seam(ob,path,name+" | sewn edge",.00062)
    # Inspect final subdivided mesh, not just the solver's coarse input.
    bpy.context.view_layer.update()
    final=np.array([tuple(ob.matrix_world@v.co) for v in ob.data.vertices])
    final_gaps=[]
    for p in final[final[:,2]<final[:,2].min()+.06][::3]:
        q=hit_world(seat,(p[0],p[1],2),(0,0,-1))
        if q is not None:final_gaps.append(float(p[2]-q.z))
    final_gap=min(final_gaps) if final_gaps else None
    bm=bmesh.new();bm.from_mesh(ob.data);final_volume=abs(bm.calc_volume(signed=True));bm.free()
    # Contact diagnostics are recorded, not confused with aesthetic acceptance.
    assert .68<=final_volume/initial_volume<=1.48,(name,"invalid final fill volume",final_volume/initial_volume)
    report.append({"part":name,"mode":mode,"internal_spring_settings":internal,"rejected_frames":rejected,"gravity_m_s2":-9.81,"pressure":22,"frame":fr,
        "drop_mm":round(fall*1000,2),"max_displacement_mm":round(displacement*1000,2),
        "sampled_seat_gap_mm":round(gap*1000,2),"sampled_penetration_mm":round(penetration*1000,2) if mode!="static_contact_fallback" else None,
        "sampled_contact_pass":bool(abs(gap-.0025)<.012 and penetration<.008) if mode!="static_contact_fallback" else None,
        "world_extent_mm":[round(x*1000,2) for x in extent],
        "final_sampled_seat_gap_mm":round(final_gap*1000,2) if final_gap is not None else None,
        "final_volume_ratio":round(final_volume/initial_volume,3),
        "note":"Accepted dynamics or explicit static fallback; sampled contact diagnostics are not a full intersection test"})
    print("FLOAT_PILLOW_PHYSICS",name,report[-1],flush=True)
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
    tailored("Seat module "+str(i+1),(sw,.765,.429),(.046,.151,.145),8,"seat",(x,-.1425,.2305))
    tailored("Full-height back module "+str(i+1),(sw,.285,.744),(.049,.087,.091),7,"back",(x,.3825,.388))
for i,sgn in enumerate((-1,1)):
    tailored("Armrest "+str(i+1),(arm,1.05,.619),(.098,.102,.090),7,"arm",(sgn*(W-arm)/2,0,.3255))
pillow("Left rear loose pillow",.475,.415,.200,31,(-.95,.035,.65),72,-3)
pillow("Left front loose pillow",.445,.395,.190,67,(-.61,-.085,.64),70,-6)
for ob in parts:
    for mod in list(ob.modifiers):
        if mod.type=='COLLISION':ob.modifiers.remove(mod)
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
bpy.ops.export_scene.gltf(filepath=str(OUT/"FORMA_FLOAT_V17.glb"),export_format='GLB',use_selection=True)
# Studio render from the exact exported geometry. Floor is not part of the GLB.
floor_mat=material("Studio warm neutral",(.55,.52,.47),.85)
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.002))
bpy.context.object.data.materials.append(floor_mat)
def aim(o,p):o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
for loc,power,size,point in [((-3.5,-2.4,2.5),760,2.1,(0,0,.35)),((3,-2,2.8),145,3.0,(0,0,.4)),((0,3,4),275,3.0,(0,0,.3))]:
    bpy.ops.object.light_add(type='AREA',location=loc)
    l=bpy.context.object;l.data.energy=power;l.data.shape='DISK';l.data.size=size;aim(l,point)
world=bpy.data.worlds.new("Warm studio");scene.world=world;world.use_nodes=True
world.node_tree.nodes["Background"].inputs[0].default_value=(.7,.68,.64,1)
world.node_tree.nodes["Background"].inputs[1].default_value=.105
bpy.ops.object.camera_add();cam=bpy.context.object;scene.camera=cam;cam.data.type='ORTHO'
scene.render.engine='CYCLES';scene.cycles.samples=128;scene.cycles.use_denoising=False
for layer in scene.view_layers:
    if hasattr(layer.cycles,"use_denoising"):layer.cycles.use_denoising=False
scene.render.image_settings.file_format='PNG';scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX'
scene.view_settings.exposure=-.40
views=[("perspective",(4.1,-7.5,1.95),(0,0,.4),3.9,1400,900),("front",(0,-8,.41),(0,0,.41),3.55,1500,650),("side",(8,0,.42),(0,0,.42),1.35,1000,800),("back",(0,8,.41),(0,0,.41),3.55,1500,650),("detail",(-2.1,-3.1,1.55),(-.96,-.15,.53),1.30,1400,1050),("macro",(-2.6,-2.2,1.45),(-1.38,-.43,.51),.36,1200,1000)]
cam.location=views[0][1];aim(cam,views[0][2]);cam.data.ortho_scale=views[0][3]
scene.render.resolution_x=1400;scene.render.resolution_y=900
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"FORMA_FLOAT_V17.blend"))
tri=sum(len(p.vertices)-2 for ob in parts for p in ob.data.polygons)
(OUT/"report.json").write_text(json.dumps({"blender":bpy.app.version_string,"target_body_dimensions_mm":[3150,1050,760],"mesh_parts":len(parts),"triangles":tri,"simulation":report,"method":"Controlled body shells; sequential pressure cloth with internal springs, frame rejection by volume/contact, explicit intact static fallback when dynamic candidates fail. Not a coupled two-way deformable sofa solve.","material":"Packed generated irregular loop yarn color and normal maps (1024 px), increased relief and 176 mm tile; macro view for inspection"},indent=2))
for name,position,target,scale,rx,ry in views:
    cam.location=position;aim(cam,target);cam.data.ortho_scale=scale
    scene.render.resolution_x=rx;scene.render.resolution_y=ry
    scene.render.filepath=str(OUT/(name+".png"))
    bpy.ops.render.render(write_still=True)
print("FORMA_FLOAT_V17_OK",tri)
