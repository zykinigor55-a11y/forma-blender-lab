"""FORMA FLOAT V23 — tailored upholstery panels, Blender pressure solver and Cycles.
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
thread=material("Seam | compressed oat fabric",(.245,.211,.175),.92)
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
    # Continuous tailored welt: two fabric shoulders with a narrow compressed
    # central groove. Build a closed swept ribbon, not a line of disconnected beads.
    import bisect
    bpy.context.view_layer.update()
    bvh=BVHTree.FromObject(ob,bpy.context.evaluated_depsgraph_get())
    dense=[]
    for j,p in enumerate(path):
        q=path[(j+1)%len(path)]
        steps=max(2,math.ceil((q-p).length/.0025))
        for k in range(steps):
            hit=bvh.find_nearest(p.lerp(q,k/steps))
            if hit[0] is not None:dense.append(hit[0].copy())
    if len(dense)<4:raise RuntimeError(name+" seam projection failed")
    # Symmetric periodic smoothing; preserve the local upholstered contour.
    for _ in range(8):
        dense=[dense[(i-1)%len(dense)]*.25+p*.50+dense[(i+1)%len(dense)]*.25 for i,p in enumerate(dense)]
    closed=dense+[dense[0]];lens=[0.]
    for i in range(len(dense)):lens.append(lens[-1]+(closed[i+1]-closed[i]).length)
    length=lens[-1];count=max(32,int(math.ceil(length/.0065)))
    def at(d):
        d=d%length;j=min(len(dense)-1,max(0,bisect.bisect_right(lens,d)-1))
        return closed[j].lerp(closed[j+1],(d-lens[j])/max(lens[j+1]-lens[j],1e-9))
    center=[bvh.find_nearest(at(i*length/count))[0].copy() for i in range(count)]
    # Rounded cross section, metres. Both lips are upholstered fabric; groove is
    # a shallow compressed valley, never a raised dark cord. The lower contour
    # is buried under the body surface and closes the mesh.
    profile=[(-.0058,-.00085),(-.0050,.00012),(-.0038,.00105),
             (-.0024,.00160),(-.00125,.00100),(0.,.00020),
             (.00125,.00100),(.0024,.00160),(.0038,.00105),
             (.0050,.00012),(.0058,-.00085),(0.,-.00120)]
    # Localized shell relief, broad enough to survive LOD on body.
    kd=KDTree(len(center))
    for i,p in enumerate(center):kd.insert(p,i)
    kd.balance()
    ob.data.update()
    for v in ob.data.vertices:
        _,_,d=kd.find(v.co)
        if d>.015:continue
        v.co-=v.normal.copy()*.0008*math.exp(-(d/.0048)**2)
    ob.data.update();bpy.context.view_layer.update()
    bvh=BVHTree.FromObject(ob,bpy.context.evaluated_depsgraph_get())
    verts=[];faces=[];frames=[]
    for i,p in enumerate(center):
        hit=bvh.find_nearest(p);p,n=hit[0],hit[1].normalized()
        tangent=center[(i+1)%count]-center[(i-1)%count]
        tangent=(tangent-n*tangent.dot(n)).normalized()
        if tangent.length<.5:raise RuntimeError("Invalid seam tangent")
        across=n.cross(tangent).normalized()
        frames.append((p,n,tangent,across))
        for w,z in profile:
            h=bvh.find_nearest(p+across*w)
            verts.append(tuple(h[0]+h[1].normalized()*z))
    m=len(profile)
    for i in range(count):
        j=(i+1)%count
        for k in range(m):
            l=(k+1)%m
            faces.append((i*m+k,j*m+k,j*m+l,i*m+l))
    welt=mesh_obj(name+" | continuous fabric seam",verts,faces)
    welt.data.materials.append(fabric);welt.data.materials.append(thread)
    uv=welt.data.uv_layers.new(name="Fabric UV")
    for poly in welt.data.polygons:
        # Preserve longitudinal textile scale and smooth normals across the profile.
        # mesh_obj recalculates orientation, so derive UVs from vertex indices.
        indices=[welt.data.loops[li].vertex_index for li in poly.loop_indices]
        rings=[i//m for i in indices];wrap=max(rings)-min(rings)>1
        for li,i in zip(poly.loop_indices,indices):
            ring=i//m
            if wrap and ring==0:ring=count
            uv.data[li].uv=(ring*length/count/.176,(profile[i%m][0]+.006)/.176)
        poly.use_smooth=True
        ks=set(i%m for i in indices)
        if ks in ({4,5},{5,6}):poly.material_index=1
    welt.parent=ob;parts.append(welt)
    report.append({"part":ob.name,"seam_length_mm":round(length*1000,1),"seam_profile_width_mm":11.6,"shoulder_height_mm":1.6,"seam_rings":count,"seam_triangles":count*m*2,"method":"continuous surface-conforming closed twin-lip fabric seam; no generic decimation"})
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
            if False:
                pass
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
# Record real support regions in sofa local coordinates (Blender Z-up, GLB Y-up).
bpy.context.view_layer.update()
supports=[]
for ob in parts:
    if not (ob.name.startswith(("Seat module ","Armrest ","Full-height back module ")) and " | " not in ob.name):continue
    name=ob.name
    role="seat" if name.startswith("Seat") else "arm" if name.startswith("Arm") else "back"
    coords=[ob.matrix_world@v.co for v in ob.data.vertices]
    lo=[min(v[i] for v in coords) for i in range(3)]
    hi=[max(v[i] for v in coords) for i in range(3)]
    supports.append({"mesh_name":name,"role":role,"bounds_glb_y_up_m":{"min":[lo[0],lo[2],-hi[1]],"max":[hi[0],hi[2],-lo[1]]}})
assert len(supports)==6
(OUT/"textile-placement.json").write_text(json.dumps({"units":"metres","axis":"glTF Y-up, front +Z","supports":supports,"contact_offset_m":.0015,"note":"Use actual seat/arm triangle raycasts; bounds are hints, not flat contact planes. Independent textile meshes remain separate."},indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"FORMA_FLOAT_V23.blend"))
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
        elif "continuous fabric seam" in name:target=n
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
    path=OUT/("FORMA_FLOAT_V23"+label+".glb")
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
export_lod("",14000,0,0,False,180000)
export_lod("_TABLET",7000,0,0,False,110000)
(OUT/"report.json").write_text(json.dumps({"blender":bpy.app.version_string,"target_body_dimensions_mm":[3150,1050,760],"mesh_parts":len(parts),"master_triangles":tri,"lods":lod_report,"simulation":report,"method":"Bare modular sofa with six tailored upholstery shells and continuous fabric seam ribbons. No pillows or throw included.","material":"Fabric color/normal/16-bit height at 176 mm tile; unique UV wrinkle displacement atlases packed and applied to geometry; continuous two-lip fabric seam with central compression groove, preserved in both LODs."},indent=2))
if os.environ.get("FORMA_CYCLES","0")=="1":
    for name,position,target,scale,rx,ry in views:
        cam.location=position;aim(cam,target);cam.data.ortho_scale=scale
        scene.render.resolution_x=rx;scene.render.resolution_y=ry
        scene.render.filepath=str(OUT/(name+".png"))
        bpy.ops.render.render(write_still=True)
print("FORMA_FLOAT_V23_OK",tri)
