"""FORMA FLOAT V22 — tailored upholstery panels, Blender pressure solver and Cycles.
Metres. Controlled body, sequential free gravity cloth pillows with collision.
"""
import bpy, math, os, json, random, bmesh
import numpy as np
from PIL import Image
from pathlib import Path
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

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
rgb=np.clip(np.array([155,145,131])[None,None,:]+h[:,:,None]*9.5+field(8)[:,:,None]*5,0,255).astype('uint8')
Image.fromarray(rgb).save(OUT/"fabric_base.png")
Image.fromarray(np.clip((.5+h*.13)*65535,0,65535).astype(np.uint16)).save(OUT/"fabric_height_16bit.png")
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
thread=material("Seam | matching oat thread",(.205,.175,.143),.90)
stitch_mat=material("Warm matching sewing thread",(.32,.28,.235),.9)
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
def detail_uv(ob,ids,N,pillow=False):
    # Unique non-overlapping 3x2 atlas for tailored panels (two tiles for pillows).
    # Texture UV stays separate and continues to tile at physical fabric scale.
    inverse={idx:key for key,idx in ids.items()}
    uv=ob.data.uv_layers.new(name="UpholsteryDetail")
    for p in ob.data.polygons:
        keys=[inverse[i] for i in p.vertices]
        if pillow:
            side=next(k[2] for k in keys if k[2]!=0)
            tile=0 if side==1 else 1
            axes=(0,1); limits=(N-1,N-1)
        else:
            a=next(i for i in range(3) if all(k[i]==keys[0][i] for k in keys) and keys[0][i] in (0,N[i]-1))
            tile=2*a+int(keys[0][a]!=0)
            axes=tuple(i for i in range(3) if i!=a);limits=tuple(N[i]-1 for i in axes)
        for li in p.loop_indices:
            k=inverse[ob.data.loops[li].vertex_index]
            u=k[axes[0]]/limits[0];v=k[axes[1]]/limits[1]
            uv.data[li].uv=((tile%3+.025+.95*u)/3,(tile//3+.025+.95*v)/2)
    ob.data.uv_layers.active=ob.data.uv_layers["Fabric UV"]
    ob.data.uv_layers["Fabric UV"].active_render=True

def wrinkle_displacement(ob,kind):
    # Authored 16-bit height atlas, unique per part, in meters with midpoint 0.5.
    # Short folds taper near sewn boundaries. Never repeat large folds with fabric tile.
    size=1024; atlas=np.zeros((size,size),dtype=np.float32)
    seed=sum((i+1)*ord(c) for i,c in enumerate(ob.name))
    rng=np.random.default_rng(seed)
    for tile in range(2 if kind=="pillow" else 6):
        ix0=int(tile%3*size/3);ix1=int((tile%3+1)*size/3)
        iy0=int(tile//3*size/2);iy1=int((tile//3+1)*size/2)
        yy,xx=np.mgrid[iy0:iy1,ix0:ix1]
        u=((xx+.5)/size*3-tile%3-.025)/.95
        v=((yy+.5)/size*2-tile//3-.025)/.95
        z=np.zeros_like(u)
        for edge in range(4):
            d=[u,1-u,v,1-v][edge]
            along=v if edge<2 else u
            count=5 if kind=="pillow" else 3
            for j in range(count):
                center=(j+.5)/count+rng.uniform(-.07,.07)
                length=rng.uniform(.06,.16 if kind=="pillow" else .10)
                width=rng.uniform(.008,.018)
                amp=rng.uniform(.0015,.0038) if kind=="pillow" else rng.uniform(.0005,.0015)
                q=(along-center-rng.uniform(-.4,.4)*d)/width
                envelope=(1-np.exp(-np.maximum(d,0)/.018))*np.exp(-np.maximum(d,0)/length)
                z+=amp*envelope*(.72*np.exp(-((q-1.1)/.85)**2)-np.exp(-q*q))
        # No abrupt ridges between atlas islands.
        border=np.minimum(np.minimum(u,1-u),np.minimum(v,1-v))
        z*=np.clip(border/.025,0,1)
        z=np.where((u>=0)&(u<=1)&(v>=0)&(v<=1),z,0)
        atlas[iy0:iy1,ix0:ix1]=z
    atlas=np.clip(atlas,-.004,.004)
    slug=ob.name.lower().replace(" ","_").replace("|","_")
    file=OUT/(slug+"_wrinkle_displacement_16bit.png")
    # PNG image rows are top-down; UV v=0 is bottom, so flip saved atlas.
    Image.fromarray(np.round(np.flipud(.5+atlas/.008)*65535).astype(np.uint16)).save(file)
    img=bpy.data.images.load(str(file));img.colorspace_settings.name="Non-Color";img.pack()
    tex=bpy.data.textures.new(slug+" | unique fold displacement",type="IMAGE");tex.image=img
    active(ob)
    mod=ob.modifiers.new("UV tailored wrinkles | 16-bit displacement","DISPLACE")
    mod.texture=tex;mod.texture_coords="UV";mod.uv_layer="UpholsteryDetail"
    mod.direction="NORMAL";mod.mid_level=.5;mod.strength=.008
    bpy.ops.object.modifier_apply(modifier=mod.name)
    ob.data.uv_layers.active=ob.data.uv_layers["Fabric UV"]
    ob.data.uv_layers["Fabric UV"].active_render=True
    ob.data.update()
    report.append({"part":ob.name,"detail_uv":"UpholsteryDetail","height_map":file.name,"height_range_mm":[round(float(atlas.min())*1000,3),round(float(atlas.max())*1000,3)],"displacement":"applied to mesh; original 16-bit map packed in BLEND"})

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
    bpy.context.view_layer.update()
    bvh=BVHTree.FromObject(ob,bpy.context.evaluated_depsgraph_get())
    pts=[]
    for j,p in enumerate(path):
        q=path[(j+1)%len(path)]
        steps=max(2,math.ceil((q-p).length/.003))
        for k in range(steps):
            hit=bvh.find_nearest(p.lerp(q,k/steps))
            if hit[0] is not None:pts.append(hit[0].copy())
    if len(pts)<4:raise RuntimeError(name+" seam projection failed")
    # Smooth the cyclic seam trajectory before projection; no piecewise straight jumps.
    for _ in range(3):
        pts=[p*.25+pts[(i+1)%len(pts)]*.25+p*.50 for i,p in enumerate(pts)]
        pts=[pts[(i-1)%len(pts)]*.20+p*.60+pts[(i+1)%len(pts)]*.20 for i,p in enumerate(pts)]
    pts=[bvh.find_nearest(p)[0].copy() for p in pts]
    kd=KDTree(len(pts))
    for i,p in enumerate(pts):kd.insert(p,i)
    kd.balance()
    ob.data.update()
    for v in ob.data.vertices:
        _,_,d=kd.find(v.co)
        if d>.016:continue
        n=v.normal.copy()
        channel=.0018*math.exp(-(d/.0040)**2)
        shoulder=.0016*math.exp(-((d-.0048)/.0032)**2)
        v.co+=n*(shoulder-channel)
    ob.data.update();bpy.context.view_layer.update()
    bvh=BVHTree.FromObject(ob,bpy.context.evaluated_depsgraph_get())
    contour=[]
    for p in pts:
        hit=bvh.find_nearest(p)
        if hit[0] is not None:contour.append(hit[0]+hit[1]*.00012)
    cu=bpy.data.curves.new(name+" | recessed join",'CURVE');cu.dimensions='3D'
    cu.bevel_depth=.00056;cu.bevel_resolution=2
    sp=cu.splines.new('POLY');sp.points.add(len(contour)-1);sp.use_cyclic_u=True
    for p,co in zip(sp.points,contour):p.co=(*co,1)
    so=bpy.data.objects.new(name+" | recessed join",cu);scene.collection.objects.link(so)
    so.data.materials.append(thread);active(so);bpy.ops.object.convert(target='MESH')
    so=bpy.context.object;so.parent=ob
    for p in so.data.polygons:p.use_smooth=True
    parts.append(so)
    # Short individually closed stitch meshes, tangent to actual displaced fabric.
    closed=contour+[contour[0]];lens=[0.]
    for j in range(len(contour)):lens.append(lens[-1]+(closed[j+1]-closed[j]).length)
    length=lens[-1]
    if length<.02:return
    import bisect
    def at(d):
        d=d%length;j=min(len(contour)-1,max(0,bisect.bisect_right(lens,d)-1))
        return closed[j].lerp(closed[j+1],(d-lens[j])/max(lens[j+1]-lens[j],1e-9))
    vs=[];fs=[];count=max(1,int(length/.0042))
    for k in range(count):
        d=k*length/count;p=at(d);q=at(d+.0020)
        tangent=q-p
        if tangent.length<1e-6:continue
        tangent.normalize()
        hit=bvh.find_nearest((p+q)*.5)
        if hit[0] is None:continue
        across=hit[1].cross(tangent)
        if across.length<1e-6:continue
        across.normalize();samples=[]
        for t in (0,.5,1):
            h=bvh.find_nearest(p.lerp(q,t)+across*.0040)
            if h[0] is not None:samples.append((h[0]+h[1]*.00012,h[1]))
        if len(samples)!=3:continue
        offset=len(vs)
        for j,(center,normal) in enumerate(samples):
            axis=normal.cross(tangent)
            if axis.length<1e-6:axis=across.copy()
            axis.normalize();normal=tangent.cross(axis).normalized()
            rr=.00023*(.5 if j!=1 else 1)
            for n in range(6):
                theta=2*math.pi*n/6
                vs.append(tuple(center+rr*(axis*math.cos(theta)+normal*math.sin(theta))))
        for j in range(2):
            for n in range(6):
                m=(n+1)%6
                fs.append((offset+j*6+n,offset+j*6+m,offset+(j+1)*6+m,offset+(j+1)*6+n))
        fs.append(tuple(offset+n for n in reversed(range(6))))
        fs.append(tuple(offset+12+n for n in range(6)))
    if vs:
        st=mesh_obj(name+" | fine lockstitch",vs,fs);st.data.materials.append(stitch_mat)
        st.parent=ob;parts.append(st)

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
            q[2]+=.062*crown*max(nrm[2],0)
            q[1]-=.022*(1-t[0]**2)*(1-t[2]**2)*max(-nrm[1],0)
            q[1]-=.010*(1-t[2]**2)*max(-nrm[1],0)
            if loc[0]<0:
                q[2]-=.009*math.exp(-((t[0]+.22)/.48)**2-((t[1]-.60)/.37)**2)*max(nrm[2],0)
        elif kind=='arm':
            q[2]+=.035*crown*max(nrm[2],0)
            q[1]-=.008*(1-t[2]**2)*max(-nrm[1],0)
            q[0]+=.012*(1-t[1]**2)*(1-t[2]**2)*nrm[0]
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
    detail_uv(ob,ids,N)
    # Perimeter of front panel, a continuous actual seam; not floating stitches.
    loop=[(i,0,0) for i in range(N[0])]+[(N[0]-1,0,j) for j in range(1,N[2])]+[(i,0,N[2]-1) for i in range(N[0]-2,-1,-1)]+[(0,0,j) for j in range(N[2]-2,0,-1)]
    ob=simulate(ob,pins,pressure)
    fit(ob,dims)
    path=[ob.data.vertices[ids[k]].co.copy() for k in loop]
    smooth(ob,2); fit(ob,dims)
    wrinkle_displacement(ob,kind)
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
    creases=[(rng.uniform(-.82,.82),rng.uniform(.035,.085),rng.uniform(.002,.006)) for _ in range(8)]
    def vtx(i,j,side):
        edge=i in (0,N-1) or j in (0,N-1)
        key=(i,j,0 if edge else side)
        if key in ids:return ids[key]
        u=2*i/(N-1)-1; v=2*j/(N-1)-1
        x=w*.5*u*(1-.06*abs(v)**6)+.012*v*(1-u*u)+.004*math.sin(4*v+seed)*(1-u*u)
        y=h*.5*v*(1-.055*abs(u)**6)+.009*math.sin(3.2*u)+.004*math.sin(7*u+seed)
        env=max(0,(1-abs(u)**2.6)*(1-abs(v)**2.4))**.58
        z=side*depth*.5*env*(1+.075*u-.08*v)+.009*(1-u*u)*v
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
                    z+=side*.0045*wave*(.6*math.exp(-(q-1)**2)-math.exp(-q*q))
        ids[key]=len(verts);verts.append((x,y,z))
        return ids[key]
    for side in (1,-1):
        for i in range(N-1):
            for j in range(N-1):
                f=[vtx(i,j,side),vtx(i+1,j,side),vtx(i+1,j+1,side),vtx(i,j+1,side)]
                faces.append(f if side==1 else f[::-1]);uvs.append((0,1))
    ob=mesh_obj(name,verts,faces,uvs)
    detail_uv(ob,ids,N,pillow=True)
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
    st.quality=12; st.mass=.030
    st.tension_stiffness=32;st.compression_stiffness=26;st.shear_stiffness=20;st.bending_stiffness=.30
    st.air_damping=7;st.use_pressure=True;st.uniform_pressure_force=12
    if hasattr(st,"use_pressure_volume") and hasattr(st,"target_volume"):
        st.use_pressure_volume=True;st.target_volume=initial_volume*1.025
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
        if fr<4 or fr%2:continue
        dg=bpy.context.evaluated_depsgraph_get()
        ev=ob.evaluated_get(dg)
        co=np.array([tuple(v.co) for v in ev.data.vertices])
        if co.shape!=initial.shape or not np.isfinite(co).all():continue
        vr=volume(co)/max(v0,1e-9)
        if not .88<=vr<=1.22:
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
        if penetration>.006:
            rejected["penetration"]+=1;continue
        if not -.004<=gap<=.008:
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
    smooth(ob,2)
    wrinkle_displacement(ob,"pillow")
    ob.data.materials.append(fabric);parts.append(ob)
    # Post-simulation sculpting: settle actual final shell, not its pre-subdivision bounds.
    # Compress the low edge gently toward seat, resolve shallow intersections against colliders.
    # Keep the solver candidate as the source; this is contact sculpting, not a second cloth solve.
    bpy.context.view_layer.update()
    arr=np.array([tuple(v.co) for v in ob.data.vertices])
    low=float(arr[:,2].min())
    lower=arr[arr[:,2]<low+.07]
    gg=[]
    for p in lower[::3]:
        q=hit_world(seat,(p[0],p[1],2),(0,0,-1))
        if q is not None:gg.append(float(p[2]-q.z))
    shift=float(np.clip(.0008-min(gg),-.025,.025)) if gg else 0.
    for v in ob.data.vertices:v.co.z+=shift
    path=[p+Vector((0,0,shift)) for p in path]
    ob.data.update();bpy.context.view_layer.update()
    # Signed closest-point contact on the closed collider meshes. All points here are world space.
    coll_bvh=[]
    for target in colliders:
        world_verts=[target.matrix_world@v.co for v in target.data.vertices]
        faces=[tuple(p.vertices) for p in target.data.polygons]
        coll_bvh.append(BVHTree.FromPolygons(world_verts,faces,all_triangles=False))
    floor_z=min(v.co.z for v in ob.data.vertices)
    def contact_sculpt(co):
        p=co.copy()
        # Flatten a narrow contact band at the lower seam, taper toward the filled core.
        if p.z<floor_z+.045:
            q=hit_world(seat,(p.x,p.y,2),(0,0,-1))
            if q is not None:
                d=p.z-q.z
                if 0<d<.040:
                    t=max(0,1-(p.z-floor_z)/.045)
                    p.z-=min(.011,d*.72)*t*t
        for tree in coll_bvh:
            hit=tree.find_nearest(p)
            if hit[0] is None:continue
            dist=(p-hit[0]).dot(hit[1])
            if dist<.00065 and hit[3]<.060:
                p+=hit[1]*min(.028,.00065-dist)
        return p
    max_correction=0.
    for v in ob.data.vertices:
        old=v.co.copy();v.co=contact_sculpt(old)
        max_correction=max(max_correction,(v.co-old).length)
    path=[contact_sculpt(p) for p in path]
    ob.data.update();bpy.context.view_layer.update()
    seam(ob,path,name+" | sewn edge",.00062)
    # Inspect final subdivided mesh, not just the solver's coarse input.
    bpy.context.view_layer.update()
    final=np.array([tuple(ob.matrix_world@v.co) for v in ob.data.vertices])
    final_gaps=[]
    for p in final[final[:,2]<final[:,2].min()+.06][::3]:
        q=hit_world(seat,(p[0],p[1],2),(0,0,-1))
        if q is not None:final_gaps.append(float(p[2]-q.z))
    final_gap=min(final_gaps) if final_gaps else None
    final_pen=0.
    for p in final[::4]:
        for tree in coll_bvh:
            hit=tree.find_nearest(Vector(p))
            if hit[0] is not None and hit[3]<.060:
                final_pen=max(final_pen,-(Vector(p)-hit[0]).dot(hit[1]))
    bm=bmesh.new();bm.from_mesh(ob.data);final_volume=abs(bm.calc_volume(signed=True));bm.free()
    # Contact diagnostics are recorded, not confused with aesthetic acceptance.
    assert .68<=final_volume/initial_volume<=1.48,(name,"invalid final fill volume",final_volume/initial_volume)
    report.append({"part":name,"mode":mode,"internal_spring_settings":internal,"rejected_frames":rejected,"gravity_m_s2":-9.81,"pressure":12,"frame":fr,
        "drop_mm":round(fall*1000,2),"max_displacement_mm":round(displacement*1000,2),
        "sampled_seat_gap_mm":round(gap*1000,2),"sampled_penetration_mm":round(penetration*1000,2) if mode!="static_contact_fallback" else None,
        "sampled_contact_pass":bool(abs(gap-.0025)<.012 and penetration<.008) if mode!="static_contact_fallback" else None,
        "world_extent_mm":[round(x*1000,2) for x in extent],
        "final_sampled_seat_gap_mm":round(final_gap*1000,2) if final_gap is not None else None,
        "final_volume_ratio":round(final_volume/initial_volume,3),
        "final_sampled_penetration_mm":round(final_pen*1000,2),
        "contact_sculpt_max_mm":round(max_correction*1000,2),
        "seat_alignment_mm":round(shift*1000,2),
        "note":"Accepted dynamics or explicit static fallback followed by geometric contact sculpting; diagnostics sampled, not full collision certification"})
    print("FLOAT_PILLOW_PHYSICS",name,report[-1],flush=True)
    return ob

def imported_pillows():
    source=Path(os.environ.get("FORMA_PILLOW_SOURCE","source/throw_pillows.gltf")).resolve()
    if not source.is_file():
        report.append({"mode":"import_failed","reason":"CC0 source not downloaded","fallback":"existing authored pillows"})
        return False
    before=set(bpy.data.objects)
    added=[]
    try:
        bpy.ops.import_scene.gltf(filepath=str(source))
        added=[o for o in bpy.data.objects if o not in before]
        candidates=[]
        for ob in added:
            if ob.type!="MESH":continue
            world=np.array([tuple(ob.matrix_world@v.co) for v in ob.data.vertices])
            bm=bmesh.new();bm.from_mesh(ob.data)
            bm.verts.ensure_lookup_table()
            # Split connected shells after joining coincident UV seam vertices.
            for v in bm.verts:v.co=world[v.index]
            bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.00003)
            bm.verts.index_update()
            seen=set()
            for seed in bm.verts:
                if seed in seen:continue
                todo=[seed];seen.add(seed);vs=[]
                while todo:
                    v=todo.pop();vs.append(v)
                    for e in v.link_edges:
                        n=e.other_vert(v)
                        if n not in seen:seen.add(n);todo.append(n)
                if len(vs)<150:continue
                index={v:i for i,v in enumerate(vs)}
                faces=set(f for v in vs for f in v.link_faces)
                if not faces:continue
                if any(not e.is_manifold for v in vs for e in v.link_edges):continue
                xyz=np.array([tuple(v.co) for v in vs])
                centered=xyz-xyz.mean(axis=0)
                _,_,axes=np.linalg.svd(centered,full_matrices=False)
                local=centered@axes.T
                extent=np.ptp(local,axis=0)
                # Only plausible closed cushion shells, no trim/flat decorative planes.
                if min(extent)<.025 or max(extent)>.95 or extent[1]/extent[0]<.58 or extent[2]/extent[1]>.85:continue
                candidates.append((float(np.prod(extent)),local,[tuple(index[v] for v in f.verts) for f in faces],extent.tolist()))
            bm.free()
        if len(candidates)<2:raise RuntimeError("Expected two distinct closed cushion shells from Poly Haven")
        candidates.sort(key=lambda x:x[0],reverse=True)
        for ob in added:
            if ob.name in bpy.data.objects:bpy.data.objects.remove(ob,do_unlink=True)
        added=[]
        seat=bpy.data.objects["Seat module 1"];back=bpy.data.objects["Full-height back module 1"];armob=bpy.data.objects["Armrest 1"]
        def hit(target,origin,direction):
            inv=target.matrix_world.inverted()
            ok,p,n,i=target.ray_cast(inv@Vector(origin),inv.to_3x3()@Vector(direction))
            return target.matrix_world@p if ok else None
        for i,(w,h,d,x,tilt,lean,tint) in enumerate([(.49,.45,.205,-.95,69,-5,(1,1,1)),(.43,.40,.18,-.59,66,-8,(.17,.18,.20)),(.48,.44,.205,.95,69,5,(.17,.18,.20)),(.39,.36,.17,.59,66,9,(1,1,1))]):
            seat=bpy.data.objects["Seat module "+str(1 if i<2 else 2)]
            back=bpy.data.objects["Full-height back module "+str(1 if i<2 else 2)]
            armob=bpy.data.objects["Armrest "+str(1 if i<2 else 2)]
            _,local,faces,raw_dims=candidates[i%2]
            co=local.copy()
            # Map principal long axes to local width/height and thin axis to depth.
            co-= (co.min(axis=0)+co.max(axis=0))*.5
            co*=np.array([w,h,d])/np.maximum(np.ptp(co,axis=0),1e-8)
            if i>=2:co[:,0]*=-1
            ob=mesh_obj("CC0 Poly Haven pillow "+str(i+1),co.tolist(),faces)
            added.append(ob)
            pm=fabric.copy();pm.name="Poly Haven | FORMA cushion textile "+str(i+1)
            col=np.clip(rgb.astype(float)*np.array(tint)[None,None,:],0,255).astype(np.uint8)
            texfile=OUT/("pillow_color_"+str(i+1)+".png");Image.fromarray(col).save(texfile)
            for nd in pm.node_tree.nodes:
                if nd.type=="TEX_IMAGE" and nd.label=="Woven yarn color":
                    nd.image=bpy.data.images.load(str(texfile));nd.image.pack()
            ob.data.materials.append(pm)
            # Reapply our common textile using physical-scale projection per polygon.
            uv=ob.data.uv_layers.new(name="Fabric UV")
            for p in ob.data.polygons:
                axes=sorted(range(3),key=lambda k:abs(p.normal[k]))[:2]
                for li in p.loop_indices:
                    v=ob.data.vertices[ob.data.loops[li].vertex_index].co
                    uv.data[li].uv=(v[axes[0]]/.176,v[axes[1]]/.176)
            ob.rotation_euler=Euler((math.radians(tilt),math.radians(lean),0),'XYZ')
            ob.location=(x,-.075-(i%2)*.15,.62)
            bpy.context.view_layer.update()
            if i<2:ob.location.x+=max(0,-1.199-min((ob.matrix_world@v.co).x for v in ob.data.vertices))
            else:ob.location.x-=max(0,max((ob.matrix_world@v.co).x for v in ob.data.vertices)-1.199)
            targets=[back]+(added[i-1:i] if i%2 else [])
            for _ in range(3):
                bpy.context.view_layer.update()
                coords=[ob.matrix_world@v.co for v in ob.data.vertices]
                gaps=[]
                for p in coords[::2]:
                    for target in targets:
                        q=hit(target,(p.x,-1,p.z),(0,1,0))
                        if q is not None:gaps.append(q.y-p.y)
                if gaps:ob.location.y+=min(min(gaps)-.003,0.)
                bpy.context.view_layer.update()
                coords=[ob.matrix_world@v.co for v in ob.data.vertices]
                low=min(p.z for p in coords)
                gaps=[]
                for p in coords:
                    if p.z>low+.035:continue
                    q=hit(seat,(p.x,p.y,2),(0,0,-1))
                    if q is not None:gaps.append(p.z-q.z)
                if not gaps:raise RuntimeError("Imported pillow has no seat support")
                ob.location.z+=.0005-min(gaps)
            bpy.context.view_layer.update()
            # Verify sampled contact after placement. Reject excessive collision or unsupported mesh.
            coords=[ob.matrix_world@v.co for v in ob.data.vertices]
            trees=[BVHTree.FromPolygons([target.matrix_world@v.co for v in target.data.vertices],[tuple(p.vertices) for p in target.data.polygons],all_triangles=False) for target in [seat,armob]+targets]
            penetration=0.
            for p in coords[::4]:
                for tree in trees:
                    nearest=tree.find_nearest(p)
                    if nearest[0] is not None and nearest[3]<.06:
                        penetration=max(penetration,-(p-nearest[0]).dot(nearest[1]))
            if penetration>.012:raise RuntimeError("Imported pillow sampled penetration %.2f mm"%(penetration*1000))
            support=[]
            zmin=min(p.z for p in coords)
            for p in coords:
                if p.z>zmin+.025:continue
                q=hit(seat,(p.x,p.y,2),(0,0,-1))
                if q is not None:support.append(p.z-q.z)
            if not support or min(support)>.006:raise RuntimeError("Pillow unsupported after fitting")
            report.append({"part":ob.name,"mode":"imported_CC0_static_fit","source":"Poly Haven Throw Pillows 01, Serhii Khromov","source_component_count":len(candidates),"source_extent_m":raw_dims,"sampled_penetration_mm":round(penetration*1000,2),"note":"Source mesh reshaped and reupholstered, not new cloth simulation. Visual check required."})
        parts.extend(added)
        return True
    except Exception as e:
        for ob in list(bpy.data.objects):
            if ob not in before:bpy.data.objects.remove(ob,do_unlink=True)
        report.append({"mode":"import_failed","reason":str(e),"fallback":"existing authored pillows"})
        print("CC0_PILLOW_IMPORT_FAILED",str(e),flush=True)
        return False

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
    tailored("Seat module "+str(i+1),(sw,.765,.429),(.048,.142,.139),8,"seat",(x,-.1425,.2305))
    tailored("Full-height back module "+str(i+1),(sw,.285,.744),(.049,.087,.091),7,"back",(x,.3825,.388))
for i,sgn in enumerate((-1,1)):
    tailored("Armrest "+str(i+1),(arm,1.05,.619),(.100,.100,.117),7,"arm",(sgn*(W-arm)/2,0,.3255))
if not imported_pillows():
    raise RuntimeError("Poly Haven source import/fit did not pass; do not substitute procedural pillows")
def add_draped_throw():
    # Original authored mesh. Longitudinal folds follow the seat then hang over
    # the front edge. This is a geometry fit, not a new physical cloth solve.
    seat=bpy.data.objects["Seat module 2"]
    inv=seat.matrix_world.inverted()
    def ray(origin,direction):
        ok,q,n,_=seat.ray_cast(inv@Vector(origin),inv.to_3x3()@Vector(direction))
        return seat.matrix_world@q if ok else None
    width=.45;nx=60;ny=112;verts=[];faces=[]
    for j in range(ny+1):
        t=j/ny
        for i in range(nx+1):
            u=i/nx-.5
            x=.25+width*u*(1+.08*math.sin(t*4))+.021*math.sin(t*6+u*2)
            fold=(.008+.012*t)*math.sin(u*24+1.1*math.sin(t*4))+ .005*math.sin(u*43+t*8)
            if t<=.47:
                y=.12-.53*(t/.47)
                q=ray((x,y,2),(0,0,-1))
                z=(q.z if q is not None else .44)+.022+fold*.58
            elif t<=.68:
                angle=(t-.47)/.21*math.pi/2
                y=-.41-.135*math.sin(angle)
                z=.44-.135*(1-math.cos(angle))+fold*.65
                q=ray((x,y,2),(0,0,-1))
                if q is not None:z=max(z,q.z+.012)
                q=ray((x,-2,z),(0,1,0))
                if q is not None:y=min(y,q.y-.014)
            else:
                v=(t-.68)/.32
                z=.305-.223*v+.010*math.sin(u*8)*v
                y=-.545-.031*v+fold
                q=ray((x,-2,z),(0,1,0))
                if q is not None:y=min(y,q.y-.012)
            verts.append((x,y,z))
    for j in range(ny):
        for i in range(nx):
            k=j*(nx+1)+i;faces.append((k,k+1,k+nx+2,k+nx+1))
    ob=mesh_obj("FORMA draped wool throw",verts,faces)
    uv=ob.data.uv_layers.new(name="Fabric UV")
    for p in ob.data.polygons:
        for li in p.loop_indices:
            i=ob.data.loops[li].vertex_index
            uv.data[li].uv=((i%(nx+1))/nx*2.7,(i//(nx+1))/ny*5)
    wool=fabric.copy();wool.name="FORMA | charcoal wool throw"
    # Chunkier weave, subdued color, no shiny tablecloth.
    wool_rgb=np.clip(rgb.astype(float)*np.array([.48,.47,.46])[None,None,:],0,255).astype(np.uint8)
    wool_path=OUT/"throw_wool_base.png";Image.fromarray(wool_rgb).save(wool_path)
    for node in wool.node_tree.nodes:
        if node.type=="TEX_IMAGE" and node.label=="Woven yarn color":
            node.image=bpy.data.images.load(str(wool_path));node.image.pack()
    ob.data.materials.append(wool)
    active(ob);mod=ob.modifiers.new("Wool fabric thickness","SOLIDIFY");mod.thickness=.0035;mod.offset=0
    bpy.ops.object.modifier_apply(modifier=mod.name)
    parts.append(ob)
    report.append({"part":ob.name,"source":"FORMA original geometry","mode":"surface-fitted geometric drape, not cloth simulation","dimensions_note":"narrow folded-over seat and hanging front edge","source_alternatives":["https://www.innerscene.com/tools/library/3d-parts/throw-blanket-original-interior-decor-f452871f","https://grab3d.com/models/furniture/blanket/"]})
add_draped_throw()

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
    if bad and "wool throw" not in ob.name.lower(): raise RuntimeError((ob.name,"nonmanifold edges",bad))
    assert all(math.isfinite(x) for v in ob.data.vertices for x in v.co)
bpy.ops.object.select_all(action='DESELECT')
for ob in parts:ob.select_set(True)
bpy.context.view_layer.objects.active=parts[0]
# Master geometry retained in BLEND; optimized GLBs exported after save.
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
scene.render.engine='CYCLES';scene.cycles.samples=144;scene.cycles.use_denoising=False
for layer in scene.view_layers:
    if hasattr(layer.cycles,"use_denoising"):layer.cycles.use_denoising=False
scene.render.image_settings.file_format='PNG';scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX'
scene.view_settings.exposure=-.40
views=[("perspective",(4.1,-7.5,1.95),(0,0,.4),3.9,1400,900),("front",(0,-8,.41),(0,0,.41),3.55,1500,650),("side",(8,0,.42),(0,0,.42),1.35,1000,800),("back",(0,8,.41),(0,0,.41),3.55,1500,650),("detail",(-2.1,-3.1,1.55),(-.96,-.15,.53),1.30,1400,1050),("macro",(-2.6,-2.2,1.45),(-1.38,-.43,.51),.36,1200,1000)]
cam.location=views[0][1];aim(cam,views[0][2]);cam.data.ortho_scale=views[0][3]
scene.render.resolution_x=1400;scene.render.resolution_y=900
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"FORMA_FLOAT_V22.blend"))
tri=sum(len(p.vertices)-2 for ob in parts for p in ob.data.polygons)
# Keep high density source in BLEND. Make independently reduced geometry for desktop and tablet.
def tri_count(ob):return sum(len(p.vertices)-2 for p in ob.data.polygons)
original={ob:ob.data for ob in parts}
lod_report=[]
def export_lod(label,body,pillows,seams,keep_stitches,cap):
    chosen=[];details=[]
    for ob in parts:
        ob.data=original[ob].copy()
        name=ob.name.lower()
        is_stitch="lockstitch" in name
        if is_stitch and not keep_stitches:continue
        n=tri_count(ob)
        if is_stitch:target=n
        elif "recessed join" in name:target=min(n,5000 if keep_stitches else 2500)
        elif "pillow" in name:target=pillows
        elif "wool throw" in name:target=7000 if keep_stitches else 4000
        elif "support" in name:target=1000
        else:target=body
        if n>target:
            active(ob);mod=ob.modifiers.new("LOD decimation","DECIMATE")
            mod.decimate_type='COLLAPSE';mod.ratio=max(.01,min(1,target/n));mod.use_collapse_triangulate=True
            bpy.ops.object.modifier_apply(modifier=mod.name)
        for poly in ob.data.polygons:poly.use_smooth=True
        chosen.append(ob);details.append({"name":ob.name,"triangles_before":n,"triangles_after":tri_count(ob)})
    active(chosen[0])
    for ob in chosen:ob.select_set(True)
    path=OUT/("FORMA_FLOAT_V22"+label+".glb")
    bpy.ops.export_scene.gltf(filepath=str(path),export_format="GLB",use_selection=True)
    # Count actual triangles in exported GLB, including any selected descendants.
    import struct
    with open(path,"rb") as f:
        f.read(12);length,typ=struct.unpack("<II",f.read(8));doc=json.loads(f.read(length))
    count=0
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            acc=primitive.get("indices",primitive["attributes"]["POSITION"])
            if primitive.get("mode",4)==4:count+=doc["accessors"][acc]["count"]//3
    lod_report.append({"file":path.name,"triangles":count,"target_max":cap,"bytes":path.stat().st_size,"individual_stitches":keep_stitches,"parts":details})
    for ob in parts:
        old=ob.data;ob.data=original[ob]
        if old.users==0:bpy.data.meshes.remove(old)
    assert count<=cap,(label,"LOD exceeds triangle budget",count,cap)
export_lod("",14000,10000,1800,True,320000)
export_lod("_TABLET",5500,5500,1000,False,110000)
(OUT/"report.json").write_text(json.dumps({"blender":bpy.app.version_string,"target_body_dimensions_mm":[3150,1050,760],"mesh_parts":len(parts),"master_triangles":tri,"lods":lod_report,"simulation":report,"method":"Controlled body shells, four imported Poly Haven pillows with support checks; original geometric draped wool throw. No physical draping claim.","material":"Fabric color/normal/16-bit height at 176 mm tile; unique UV wrinkle displacement atlases packed and applied to geometry; recessed seam and individual stitches."},indent=2))
if os.environ.get("FORMA_CYCLES","0")=="1":
    for name,position,target,scale,rx,ry in views:
        cam.location=position;aim(cam,target);cam.data.ortho_scale=scale
        scene.render.resolution_x=rx;scene.render.resolution_y=ry
        scene.render.filepath=str(OUT/(name+".png"))
        bpy.ops.render.render(write_still=True)
print("FORMA_FLOAT_V22_OK",tri)
