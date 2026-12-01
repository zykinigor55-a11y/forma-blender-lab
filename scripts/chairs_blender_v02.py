"""FORMA CHAIRS BLENDER V02: fifteen reference-inspired editable furniture assets.
Run with Blender 4.x: blender -b --factory-startup --python-exit-code 1 --python scripts/chairs_blender_v01.py
Z up in Blender, metre units. GLB export is Y up. No external mesh or texture dependencies.
"""
import bpy, math, os, json
import numpy as np
from pathlib import Path
from mathutils import Vector
from math import sin,cos,pi,sqrt
OUT=Path(os.environ.get("FORMA_OUTPUT","output/chairs-blender-v02")).resolve()
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"models").mkdir(exist_ok=True); (OUT/"renders").mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene; scene.unit_settings.system="METRIC"
rng=np.random.default_rng(213)
N=1024
Y,X=np.mgrid[0:N,0:N]/N
MAT={}; current=None; parts=[]
def noise(fx,fy):
    a=rng.normal(size=(N,N))
    ky,kx=np.meshgrid(np.fft.fftfreq(N)*N,np.fft.fftfreq(N)*N,indexing='ij')
    v=np.fft.ifft2(np.fft.fft2(a)*np.exp(-.5*((kx/fx)**2+(ky/fy)**2))).real
    return v/(v.std()+1e-8)
def image(name,a,noncolor=False):
    a=np.asarray(a,dtype=np.float32)
    if a.ndim==2: a=np.repeat(a[:,:,None],3,axis=2)
    rgba=np.concatenate((np.clip(a,0,1),np.ones((N,N,1),np.float32)),axis=2)
    im=bpy.data.images.new(name,width=N,height=N,alpha=True)
    if noncolor: im.colorspace_settings.name='Non-Color'
    im.pixels.foreach_set(rgba.ravel()); im.update(); im.pack()
    return im
def material(key,color,rough,kind="solid",metal=0):
    m=bpy.data.materials.new(key);m.use_nodes=True;m.diffuse_color=(*color,1)
    nt=m.node_tree;p=nt.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal
    if kind in ('wood','linen','boucle','leather','cord'):
        if kind=='wood':
            phase=2*pi*(24*Y+.18*noise(3,5)+.09*np.sin(2*pi*X*2)+.035*noise(12,18))
            h=.50*np.sin(phase)+.20*np.sin(phase*2.07)+.20*noise(4,100)+.10*noise(9,180)
            variation=.075*h+.035*noise(2,8); strength=.18
        elif kind in ('linen','cord'):
            a=2*pi*(66*X+.065*noise(9,8));b=2*pi*(66*Y+.065*noise(8,9))
            h=.4*np.cos(a)+.4*np.cos(b)+.20*np.cos(a)*np.cos(b)+.12*noise(150,150)
            variation=.075*h+.018*noise(12,12);strength=.5
        elif kind=='boucle':
            h=.42*noise(145,145)+.31*noise(85,90)+.21*noise(260,260)
            h=np.tanh(h*1.6);variation=.10*h+.018*noise(9,9);strength=.85
        else:
            h=.45*noise(125,125)+.24*noise(240,240)+.12*noise(18,18)
            variation=.034*h+.024*noise(5,5);strength=.34
        rgb=np.array(color)[None,None,:]*(1+variation[:,:,None])
        tex=nt.nodes.new('ShaderNodeTexImage');tex.image=image(key+" color",rgb);tex.interpolation='Linear'
        nt.links.new(tex.outputs['Color'],p.inputs['Base Color'])
        dy,dx=np.gradient(h);normal=np.stack((-dx*strength,-dy*strength,np.ones_like(h)),axis=-1)
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
        ntex=nt.nodes.new('ShaderNodeTexImage');ntex.image=image(key+" normal",normal*.5+.5,True)
        nm=nt.nodes.new('ShaderNodeNormalMap');nm.inputs['Strength'].default_value=.75
        nt.links.new(ntex.outputs['Color'],nm.inputs['Color']);nt.links.new(nm.outputs['Normal'],p.inputs['Normal'])
    if kind in ('linen','boucle','cord') and p.inputs.get('Sheen Weight'):p.inputs['Sheen Weight'].default_value=.23
    MAT[key]=m;print('MATERIAL READY',key,flush=True);return m
material('Oak',(.59,.42,.26),.43,'wood')
material('Walnut',(.32,.18,.095),.42,'wood')
material('Smoked oak',(.19,.12,.075),.46,'wood')
material('Oat linen',(.58,.49,.38),.81,'linen')
material('Ivory boucle',(.82,.75,.62),.86,'boucle')
material('Sand fabric',(.65,.54,.41),.82,'linen')
material('Olive fabric',(.20,.24,.14),.84,'linen')
material('Graphite fabric',(.10,.105,.10),.78,'linen')
material('Cognac leather',(.34,.115,.045),.49,'leather')
material('Paper cord',(.62,.43,.22),.85,'cord')
material('Black steel',(.027,.028,.029),.35,'solid',.72)
material('Bronze',(.37,.23,.10),.34,'solid',.78)
material('Graphite steel',(.075,.079,.075),.38,'solid',.65)
material('Greige shell',(.49,.45,.39),.52)
material('Ivory shell',(.78,.74,.65),.50)
material('Olive shell',(.22,.26,.16),.52)
material('Glide',(.035,.032,.028),.62)
def make_mesh(name,vs,faces,mat,uv=None):
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(vs,[],faces);mesh.update()
    ob=bpy.data.objects.new(name,mesh);current.objects.link(ob);ob.data.materials.append(MAT[mat]);parts.append(ob)
    for p in mesh.polygons:p.use_smooth=True
    if uv is not None:
        layer=mesh.uv_layers.new(name='UVMap')
        for p in mesh.polygons:
            for li in p.loop_indices:layer.data[li].uv=uv[mesh.loops[li].vertex_index]
    return ob
def loft(name,rings,mat,uv_mode='surface'):
    rings=np.asarray(rings,dtype=float);k,n,_=rings.shape;vs=rings.reshape(-1,3).tolist();fs=[]
    for j in range(k-1):
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n;c=b+n;d=a+n;fs.append((a,b,c,d))
    for j,rev in ((0,True),(k-1,False)):
        c=len(vs);vs.append(rings[j].mean(axis=0).tolist())
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n;fs.append((c,b,a) if rev else (c,a,b))
    if uv_mode=='length':
        uv=[(j/max(k-1,1),i/n) for j in range(k) for i in range(n)]+[(0,.5),(1,.5)]
    elif uv_mode=='back':
        uv=[(v[0]*2+.5,v[2]*3) for v in vs]
    else:uv=[(v[0]*2+.5,v[1]*2+.5) for v in vs]
    ob=make_mesh(name,vs,fs,mat,uv)
    import bmesh
    bm=bmesh.new();bm.from_mesh(ob.data);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(ob.data);bm.free()
    # Per-corner UVs avoid collapsed tangents on the vertical walls and cap seams.
    layer=ob.data.uv_layers.active
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(rings.mean(axis=1),axis=0),axis=1))]
    length=length/max(length[-1],1e-6)
    for p in ob.data.polygons:
        ids=list(p.vertices)
        if all(i<k*n for i in ids):
            js=[i//n for i in ids];ii=[i%n for i in ids];seam=max(ii)-min(ii)>n/2
            for li,j,i in zip(p.loop_indices,js,ii):
                vv=rings[j,i];t=(i+n if seam and i==0 else i)/n
                if uv_mode=='length':uvv=(length[j],t)
                elif uv_mode=='surface' and abs(p.normal.z)>.6:uvv=(vv[0]*2+.5,vv[1]*2+.5)
                elif uv_mode=='back' and abs(p.normal.y)>.6:uvv=(vv[0]*2+.5,vv[2]*3)
                else:uvv=(t,length[j]*.6)
                layer.data[li].uv=uvv
        else:
            axis=int(np.argmax(np.abs(p.normal)));axes=[i for i in range(3) if i!=axis]
            for li,i in zip(p.loop_indices,ids):
                vv=ob.data.vertices[i].co;layer.data[li].uv=(vv[axes[0]]*3+.5,vv[axes[1]]*3+.5)
    return ob
def superellipse(w,d,n=96,p=3):
    return [(w/2*math.copysign(abs(cos(t))**(2/p),cos(t)),d/2*math.copysign(abs(sin(t))**(2/p),sin(t))) for t in np.linspace(0,2*pi,n,endpoint=False)]
def seat(name,w,d,z,t,mat,p=3.2,cy=0,crown=.007,soft=True):
    xy=np.array(superellipse(w,d,112,p));rings=[]
    prof=[(0,.84),(.04,.92),(.12,.975),(.28,1),(.48,1),(.65,.985),(.82,.94),(.94,.82),(.985,.45),(1,.025)] if soft else [(0,.92),(.12,.98),(.35,1),(.68,1),(.92,.98),(1,.92)]
    for f,s in prof:
        a=xy*s; zz=z+t*f+crown*f*(1-(a[:,0]/(w/2))**2)*(.75+.25*(1-(a[:,1]/(d/2))**2))
        if soft:
            theta=np.arctan2(a[:,1]/d,a[:,0]/w);zz+=.0015*np.sin(9*theta+.7)*np.sin(pi*f)**2*s**5
        rings.append(np.c_[a[:,0],a[:,1]+cy,zz])
    return loft(name,rings,mat)
def interp(points,steps):
    p=np.array(points,float);n=len(p);out=[]
    for u in np.linspace(0,n-1,steps):
        i=min(int(u),n-2);t=u-i
        a=p[max(0,i-1)];b=p[i];c=p[i+1];d=p[min(n-1,i+2)]
        out.append(.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t))
    return np.array(out)
def tube(name,points,radii,mat,steps=36,n=20,flat=1,foot=False):
    path=interp(points,steps);rr=np.interp(np.linspace(0,1,steps),np.linspace(0,1,len(points)),np.broadcast_to(radii,(len(points),)));tang=np.gradient(path,axis=0);rings=[];prev=np.array([0.,0.,1.])
    for j,(q,v,r) in enumerate(zip(path,tang,rr)):
        v/=max(np.linalg.norm(v),1e-9);a=prev-v*np.dot(prev,v)
        if np.linalg.norm(a)<1e-5:a=np.array([1.,0.,0.])-v*v[0]
        a/=np.linalg.norm(a);b=np.cross(v,a);prev=a
        th=np.linspace(0,2*pi,n,endpoint=False);ring=q+r*(np.cos(th)[:,None]*a*flat+np.sin(th)[:,None]*b)
        if foot and j==0:ring[:,2]=0
        rings.append(ring)
    return loft(name,rings,mat,'length')
def leg(name,foot,top,mat,r0=.014,r1=.026,square=False):
    f=np.array(foot,float);t=np.array(top,float);rings=[]
    for u,r in [(0,r0*.88),(.009,r0),(.035,r0),(0.86,r1*.96),(.98,r1),(1,r1*.94)]:
        q=f+(t-f)*u;xy=np.array(superellipse(r*2,r*2,24,4 if square else 2));rings.append(np.c_[xy[:,0]+q[0],xy[:,1]+q[1],np.full(len(xy),q[2])])
    return loft(name,rings,mat,'length')
def legs(w,d,z,mat,splay=.028,steel=False,square=False,continuous=None):
    for i,(sx,sy) in enumerate([(-1,-1),(1,-1),(-1,1),(1,1)]):
        x=sx*w*.36;y=sy*d*.35;foot=(x+sx*splay,y+sy*splay,0);top=(x,y,z)
        if continuous and sy==1:
            end=continuous(sx);tube('Rear continuous upright '+str(i),[foot,top,(end[0],end[1]-.017,(z+end[2])/2),end],[.017,.026,.023,.018],mat,steps=60,flat=.86,foot=True)
        else:leg('Leg '+str(i),foot,top,mat,.009 if steel else .014,.012 if steel else .025,square)
def apron(w,d,z,mat):
    for i,(a,b) in enumerate([((-w*.36,-d*.35,z),(w*.36,-d*.35,z)),((-w*.36,d*.35,z),(w*.36,d*.35,z)),((-w*.36,-d*.35,z),(-w*.36,d*.35,z)),((w*.36,-d*.35,z),(w*.36,d*.35,z))]):
        tube('Seat frame '+str(i),[a,b],[.016,.016],mat,steps=8,n=16,flat=.90)
def back(name,w,z0,z1,y0,y1,t,curve,mat):
    th=np.linspace(0,2*pi,112,endpoint=False);rings=[]
    for f,s in [(0,.07),(.02,.59),(.07,.83),(.15,.95),(.28,1),(.5,1),(.72,.985),(.85,.95),(.94,.83),(.98,.55),(1,.06)]:
        x=w/2*s*np.sign(np.cos(th))*abs(np.cos(th))**.72
        y=y0+(y1-y0)*f-curve*(x/(w/2))**2-.012*sin(pi*f)+t/2*np.sin(th)*(.66+.34*sin(pi*f))
        zz=z0+(z1-z0)*f-.026*(x/(w/2))**2*f
        rings.append(np.c_[x,y,zz])
    return loft(name,rings,mat,'back')
def panel(name,front,backside,mat):
    h,w,_=front.shape;n=h*w;vs=np.vstack([front.reshape(-1,3),backside.reshape(-1,3)]).tolist();fs=[]
    for j in range(h-1):
        for i in range(w-1):
            a=j*w+i;b=a+1;c=b+w;d=a+w;fs.extend([(a,b,c,d),(a+n,d+n,c+n,b+n)])
    bd=list(range(w))+[j*w+w-1 for j in range(1,h)]+list(range(n-2,n-w-1,-1))+[j*w for j in range(h-2,0,-1)]
    for a,b in zip(bd,bd[1:]+bd[:1]):fs.append((a,a+n,b+n,b))
    uv=[(i/(w-1),j/(h-1)) for j in range(h) for i in range(w)]*2
    ob=make_mesh(name,vs,fs,mat,uv)
    import bmesh
    bm=bmesh.new();bm.from_mesh(ob.data);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(ob.data);bm.free()
    # Rim is an actual strip, not two coincident UV points.
    layer=ob.data.uv_layers.active
    perimeter={v:i/max(1,len(bd)) for i,v in enumerate(bd)}
    for p in ob.data.polygons:
        ids=list(p.vertices)
        if any(i<n for i in ids) and any(i>=n for i in ids):
            us=[perimeter[i%n] for i in ids];seam=max(us)-min(us)>.5
            for li,i,a in zip(p.loop_indices,ids,us):
                layer.data[li].uv=(a+1 if seam and a<.5 else a,0.08 if i>=n else 0.0)
    # Small real edge radius on the closed rim. Limit to sharp edge angles.
    mod=ob.modifiers.new('Soft manufactured rim','BEVEL');mod.width=.0018;mod.segments=3;mod.limit_method='ANGLE';mod.angle_limit=.6
    return ob
def wrap(name,w,z0,z1,ry,t,mat,arc=1.4,drop=.11):
    u,v=np.meshgrid(np.linspace(-1,1,85),np.linspace(0,1,41));a=u*arc
    x=w/2*np.sin(a)/sin(arc)*(.92+.08*np.sin(pi*v))
    y=.018+ry*np.cos(a)+.025*v
    z=z0+(z1-z0)*v-.025*u*u-drop*u*u*v
    edge=np.minimum(1,np.minimum(1-abs(u),np.minimum(v,1-v))*18);th=t*(.28+.72*np.sqrt(np.maximum(0,edge)))
    f=np.stack((x-np.sin(a)*th/2,y-np.cos(a)*th/2,z),axis=-1)
    b=np.stack((x+np.sin(a)*th/2,y+np.cos(a)*th/2,z),axis=-1)
    return panel(name,f,b,mat)
def shell(name,w,d,z,h,mat,t,wing,style=0):
    u,v=np.meshgrid(np.linspace(-1,1,75),np.linspace(0,1,89))
    # A monotonic seat-to-back profile avoids the folded top edge of the previous V02/V03.
    profiles=[(-.49*d,z+.018),(-.32*d,z+.003),(-.03*d,z),(.22*d,z+.023),(.39*d,z+.10),(.44*d,z+.22),(.49*d,h)]
    # Shape-preserving monotone cubic interpolation for the seat-to-back sweep.
    def pchip(vals):
        v=np.asarray(vals,float);d=np.diff(v);m=np.zeros_like(v);m[0]=d[0];m[-1]=d[-1]
        for j in range(1,len(v)-1):
            if d[j-1]*d[j]>0:m[j]=2*d[j-1]*d[j]/(d[j-1]+d[j])
        q=np.linspace(0,len(v)-1,89);i=np.minimum(q.astype(int),len(v)-2);t=q-i
        return (2*t**3-3*t*t+1)*v[i]+(t**3-2*t*t+t)*m[i]+(-2*t**3+3*t*t)*v[i+1]+(t**3-t*t)*m[i+1]
    curve=np.stack([pchip([p[0] for p in profiles]),pchip([p[1] for p in profiles])],axis=1)
    y=np.repeat(curve[:,0,None],75,axis=1);zz=np.repeat(curve[:,1,None],75,axis=1)
    width=(.94+.06*np.sin(pi*v)-(.10+.05*style)*v**4)
    x=w/2*u*width;y=y-(.018+.065*v**2)*u*u;zz=zz+wing*u*u*np.sin(pi*v)**.85-.046*u**6*v**8
    # Full surface normal including the cross-seat curvature.
    P=np.stack((x,y,zz),axis=-1);du=np.gradient(P,axis=1);dv=np.gradient(P,axis=0);norm=np.cross(du,dv);norm/=np.maximum(np.linalg.norm(norm,axis=-1,keepdims=True),1e-9)
    edge=np.minimum(1,np.minimum(1-abs(u),np.minimum(v,1-v))*23)
    thick=t*(.43+.57*np.sqrt(np.maximum(0,edge)))
    return panel(name,P+norm*thick[:,:,None]/2,P-norm*thick[:,:,None]/2,mat)
def shell_legs(w,d,z,mat,splay=.04,steel=False):
    # Attach to the actual underside of the curved shell, not a nominal horizontal plane.
    ob=parts[-1];verts=np.array([tuple(v.co) for v in ob.data.vertices]);low=verts[verts[:,2]<z+.09]
    for i,(sx,sy) in enumerate([(-1,-1),(1,-1),(-1,1),(1,1)]):
        x=sx*w*.32; y=(-.32 if sy<0 else .15)*d
        dist=(low[:,0]-x)**2+(low[:,1]-y)**2
        close=low[dist<=np.min(dist)+.00020]; underside=close[np.argmin(close[:,2])]
        tx,ty,tz=map(float,underside)
        foot=(sx*(w*.35+splay),sy*(d*.35+splay),0)
        leg('Fitted leg '+str(i),foot,(tx,ty,tz+.009),mat,.009 if steel else .014,.013 if steel else .023)
        tube('Hidden seat mounting boss '+str(i),[(tx,ty,tz-.012),(tx,ty,tz+.005)],[.022,.022],mat,steps=5,n=24)
def welt(w,d,z,mat,p=3.2,cy=0):
    xy=superellipse(w,d,130,p);points=[(x,y+cy,z) for x,y in xy];points+=[points[0]]
    return tube('Tailored perimeter seam',points,.00135,mat,steps=180,n=8)
def rail(points,mat,r=.020):
    return tube('Steam bent solid timber rail',points,r,mat,steps=72,n=24,flat=.82)
def start(key,name):
    global current,parts
    current=bpy.data.collections.new(key+" | "+name);scene.collection.children.link(current);parts=[]
def select(obs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:o.select_set(True)
    bpy.context.view_layer.objects.active=obs[0] if obs else None
records=[]; collections=[]
print('MATERIAL STAGE COMPLETE; STARTING CHAIR GEOMETRY',flush=True)
def finish(key,name,pair):
    bpy.context.view_layer.update()
    xyz=np.array([list(o.matrix_world@Vector(c)) for o in parts for c in o.bound_box]);lo=xyz.min(axis=0);hi=xyz.max(axis=0)
    shift=Vector((-(lo[0]+hi[0])/2,-(lo[1]+hi[1])/2,-lo[2]))
    for o in parts:o.location+=shift;o['asset']=key
    bpy.context.view_layer.update();select(parts)
    fn=OUT/'models'/(key+'.glb')
    bpy.ops.export_scene.gltf(filepath=str(fn),export_format='GLB',use_selection=True,export_materials='EXPORT',export_yup=True,export_apply=True,export_tangents=True)
    rec={'id':key,'name':name,'table_pair':pair,'dimensions_m':dict(zip(['width','depth','height'],[round(float(x),4) for x in hi-lo])),'parts':len(parts),'triangles':sum(sum(max(0,len(p.vertices)-2) for p in o.data.polygons) for o in parts),'bytes':fn.stat().st_size}
    records.append(rec);collections.append((current,list(parts),hi-lo,key));print('EXPORTED',key,flush=True)
# 01 Joy: upholstery encloses hidden rear posts.
start('01_joy','Joy')
legs(.52,.49,.445,'Oak',continuous=lambda s:(s*.175,.224,.675));apron(.49,.47,.425,'Oak');seat('Crowned upholstered seat',.51,.48,.427,.072,'Sand fabric',3.5);back('Lumbar upholstered back',.49,.49,.84,.192,.235,.104,.07,'Sand fabric');welt(.495,.466,.463,'Sand fabric',3.5);finish('01_joy','Joy','Dorian')
# 02 Sophie Lite: deep continuous upholstered tub with short curved arms.
start('02_sophie_lite','Sophie Lite')
legs(.58,.53,.447,'Smoked oak',.023,square=True);apron(.53,.49,.426,'Smoked oak');seat('Soft seat',.54,.50,.429,.077,'Ivory boucle',3.1);wrap('Curved upholstered tub',.60,.46,.86,.231,.084,'Ivory boucle',1.60,.145);welt(.53,.49,.46,'Ivory boucle',3.1);finish('02_sophie_lite','Sophie Lite','Mellow')
# 03 Chelsea: continuous timber uprights and fitted insert, no decorative floating cap.
start('03_chelsea','Chelsea')
legs(.53,.51,.43,'Walnut',.018,square=True,continuous=lambda s:(s*.202,.218,.795));apron(.51,.49,.415,'Walnut');seat('Tailored seat',.485,.48,.433,.069,'Oat linen');back('Inset upholstered back',.43,.62,.812,.19,.23,.062,.045,'Oat linen');rail([(-.205,.207,.786),(-.12,.248,.822),(0,.26,.83),(.12,.248,.822),(.205,.207,.786)],'Walnut',.019);finish('03_chelsea','Chelsea','Kalystrus')
# 04 Grace: wooden horseshoe rail ends at the side arms and meets rear uprights.
start('04_grace','Grace')
legs(.55,.51,.43,'Walnut',.023,square=True,continuous=lambda s:(s*.205,.20,.744));apron(.51,.48,.415,'Walnut');seat('Tailored boucle seat',.51,.48,.432,.071,'Ivory boucle');wrap('Curved back insert',.48,.58,.795,.205,.054,'Sand fabric',1.30,.07);rail([(-.267,.015,.665),(-.255,.145,.729),(-.19,.225,.78),(0,.264,.812),(.19,.225,.78),(.255,.145,.729),(.267,.015,.665)],'Walnut',.020);finish('04_grace','Grace','Neo Concorde')
# 05 Magda: upholstered leather armchair and independent dark timber frame.
start('05_magda','Magda')
legs(.59,.54,.444,'Smoked oak',.021,square=True);apron(.54,.50,.423,'Smoked oak');seat('Leather seat cushion',.54,.50,.426,.083,'Cognac leather',3.7);wrap('Leather wraparound back',.60,.455,.858,.235,.080,'Cognac leather',1.58,.125);welt(.525,.485,.465,'Cognac leather',3.7);finish('05_magda','Magda','Skorpio')
# 06 Beetle: separate shell and tailored seat, slender bronze legs.
start('06_beetle','Beetle')
shell('Upholstered beetle shell',.49,.51,.447,.845,'Olive fabric',.049,.031);shell_legs(.48,.49,.447,'Bronze',.047,steel=True);seat('Separate seat insert',.445,.37,.459,.032,'Olive fabric',2.5,-.053,.004);finish('06_beetle','Beetle','Mateo')
# 07 Artika: more high-backed, deep sculptural single upholstered seat.
start('07_artika','Artika')
shell('High sculptural upholstered shell',.52,.54,.447,.91,'Graphite fabric',.064,.070,1);shell_legs(.51,.51,.447,'Black steel',.039,steel=True);finish('07_artika','Artika','Big Table')
# 08 Wishbone: continuous rear uprights, true alternating woven cord at seat.
start('08_ch24','CH24 Wishbone')
legs(.54,.51,.427,'Oak',.025,continuous=lambda s:(s*.207,.213,.756));apron(.55,.52,.431,'Oak')
rail([(-.273,-.07,.655),(-.275,.08,.687),(-.211,.217,.756),(0,.271,.792),(.211,.217,.756),(.275,.08,.687),(.273,-.07,.655)],'Oak',.021)
for s in (-1,1):tube('Y fork '+str(s),[(0,.185,.44),(s*.012,.205,.576),(s*.068,.234,.70),(s*.106,.251,.773)],[.013,.015,.014,.014],'Oak',steps=46,flat=.76)
# Center lines alternate above/below at crossings, with edges tucked under the frame.
spacing=.008;xs=np.linspace(-.182,.182,47);ys=np.linspace(-.166,.166,43)
for j,y in enumerate(ys):
    pts=[(x,y,.450-.007*(1-(x/.215)**2)*(1-(y/.205)**2)+.0040*((-1)**(i+j))) for i,x in enumerate(xs)]
    pts=[(-.201,y,.431)]+pts+[(.201,y,.431)];tube('Weft cord %02d'%j,pts,.0034,'Paper cord',steps=108,n=8)
for i,x in enumerate(xs):
    pts=[(x,y,.450-.007*(1-(x/.215)**2)*(1-(y/.205)**2)-.0040*((-1)**(i+j))) for j,y in enumerate(ys)]
    pts=[(x,-.185,.431)]+pts+[(x,.185,.431)];tube('Warp cord %02d'%i,pts,.0034,'Paper cord',steps=104,n=8)
finish('08_ch24','CH24 Wishbone','Papelito')
# 09 Fiber: restrained thin organic shell and splayed wooden base.
start('09_fiber','Fiber')
shell('Thin organic shell',.49,.49,.449,.80,'Greige shell',.018,.044);shell_legs(.48,.47,.449,'Oak',.043);finish('09_fiber','Fiber','70/70')
# 10 In Between: open steam-bent timber back, shell and continuous uprights.
start('10_in_between','In Between SK1')
legs(.53,.49,.437,'Oak',.022,continuous=lambda s:(s*.252,.056,.658));apron(.49,.46,.421,'Oak');seat('Sculpted solid seat',.49,.45,.432,.026,'Oak',2.7,crown=.003,soft=False);wrap('Bent timber back',.55,.635,.815,.205,.030,'Oak',1.45,.065);finish('10_in_between','In Between SK1','SK4')
# 11 Bok: lighter angular silhouette, continuous structural back posts.
start('11_bok','Bok')
legs(.50,.49,.437,'Oak',.020,square=True,continuous=lambda s:(s*.173,.210,.773));apron(.47,.46,.417,'Oak');seat('Solid oak seat',.48,.45,.431,.027,'Oak',3.6,crown=.002,soft=False);back('Sculpted curved oak crest',.45,.695,.83,.211,.235,.039,.045,'Oak');finish('11_bok','Bok','Papelito / Neo Concorde')
# 12 Cover: wide bent plywood shell and wrap-over wooden sides.
start('12_cover','Cover')
legs(.51,.48,.437,'Smoked oak',.02,square=True,continuous=lambda s:(s*.254,.037,.655));apron(.49,.46,.416,'Smoked oak');seat('Molded plywood seat',.485,.45,.432,.021,'Smoked oak',3,crown=.003,soft=False);wrap('Bent plywood cover',.55,.615,.805,.208,.023,'Smoked oak',1.58,.070);finish('12_cover','Cover','SK4 / Dorian')
# 13 AAC 12: broader lower back, ivory shell.
start('13_aac12','AAC 12')
shell('Wide molded polypropylene shell',.52,.52,.45,.785,'Ivory shell',.022,.066,1);shell_legs(.49,.49,.45,'Oak',.049);finish('13_aac12','AAC 12','70/70 / Mateo')
# 14 Catifa 46: exceptionally thin shell, steel legs.
start('14_catifa46','Catifa 46')
shell('Thin molded shell',.46,.48,.452,.81,'Ivory shell',.013,.022);shell_legs(.46,.46,.452,'Black steel',.038,steel=True);finish('14_catifa46','Catifa 46','Skorpio / Big Table')
# 15 Standard: front tubular steel, broad formed rear steel supports.
start('15_standard','Standard')
for s in (-1,1):
    leg('Front tubular leg '+str(s),(s*.18,-.194,0),(s*.153,-.164,.435),'Graphite steel',.012,.016)
    rings=[]
    for z,x,y,w,d in [(0,s*.18,.211,.042,.066),(.025,s*.18,.208,.045,.072),(.395,s*.162,.155,.052,.087),(.44,s*.16,.17,.046,.076),(.63,s*.155,.205,.029,.036),(.76,s*.153,.238,.025,.025)]:
        xy=np.array(superellipse(w,d,32,5));rings.append(np.c_[xy[:,0]+x,xy[:,1]+y,np.full(len(xy),z)])
    loft('Folded rear support '+str(s),rings,'Graphite steel','length')
apron(.44,.46,.421,'Graphite steel');seat('Formed oak seat',.44,.445,.433,.022,'Oak',3,crown=.004,soft=False);back('Curved plywood back',.43,.655,.822,.212,.25,.025,.039,'Oak');finish('15_standard','Standard','Big Table / 70/70')
# Render the actual Blender meshes in a controlled studio, not an image generator.
studio=bpy.data.collections.new('STUDIO');scene.collection.children.link(studio)
def relocate(o):
    for c in list(o.users_collection):c.objects.unlink(o)
    studio.objects.link(o)
def aim(o,p):o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.001));floor=bpy.context.object;relocate(floor);floor.name='Studio floor'
fm=bpy.data.materials.new('Warm studio floor');fm.diffuse_color=(.52,.51,.48,1);floor.data.materials.append(fm)
def light(name,pos,power,size):
    data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=size
    o=bpy.data.objects.new(name,data);studio.objects.link(o);o.location=pos;aim(o,(0,0,.42));return o
light('Large softbox key',(-3,-4,4),520,3.0);light('Fill',(3,-2,2.7),240,2.5);light('Rim',(1,3,3.5),430,2.3)
world=bpy.data.worlds.new('Studio world');scene.world=world;world.use_nodes=True;world.node_tree.nodes['Background'].inputs[0].default_value=(.25,.25,.25,1);world.node_tree.nodes['Background'].inputs[1].default_value=.35
cam=bpy.data.objects.new('Studio camera',bpy.data.cameras.new('Studio camera'));studio.objects.link(cam);scene.camera=cam;cam.data.type='ORTHO'
scene.render.engine='CYCLES';scene.cycles.samples=96;scene.cycles.use_denoising=False;scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.025;scene.render.resolution_x=540;scene.render.resolution_y=540;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.view_settings.view_transform='AgX'
# Save the complete native file before rendering so it survives render failures.
def layout():
    for i,(col,obs,dim,key) in enumerate(collections):
        col.hide_render=False;col.hide_viewport=False
        delta=Vector(((i%5-2)*1.25,(i//5-1)*1.35,0))
        for ob in obs:ob.location+=delta
    cam.location=(6,-8,6);aim(cam,(0,0,.40));cam.data.ortho_scale=8.8
    select([collections[0][1][0]])
layout();bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'FORMA_CHAIRS_BLENDER_V02.blend'))
(OUT/'catalog.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('MASTER FILE AND CATALOG SAVED; RENDERING WITHOUT OIDN',flush=True)
# Restore each asset to its own floor-centred position for individual studio shots.
for i,(col,obs,dim,key) in enumerate(collections):
    delta=Vector(((i%5-2)*1.25,(i//5-1)*1.35,0))
    for ob in obs:ob.location-=delta
for col,_,_,_ in collections:col.hide_render=True
for col,obs,dim,key in collections:
    col.hide_render=False;cam.location=(1.7,-2.5,1.6);aim(cam,(0,0,float(dim[2])*.51));cam.data.ortho_scale=max(float(dim[2])*1.27,float(dim[0])*1.55)
    scene.render.filepath=str(OUT/'renders'/(key+'.png'));bpy.ops.render.render(write_still=True);col.hide_render=True;print('RENDERED',key,flush=True)
# Rebuild the master scene and a contact sheet.
layout()
try:
    from PIL import Image,ImageDraw,ImageFont
    board=Image.new('RGB',(1800,2440),(235,233,228));d=ImageDraw.Draw(board)
    fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    d.text((36,20),'FORMA / CHAIRS • BLENDER V02',font=ImageFont.truetype(fontpath,37),fill=(35,34,32))
    for i,r in enumerate(records):
        x=30+i%3*590;y=90+i//3*465;im=Image.open(OUT/'renders'/(r['id']+'.png')).convert('RGB');im.thumbnail((430,430))
        board.paste(im,(x+(560-im.width)//2,y));d.text((x+15,y+435),r['name'],font=ImageFont.truetype(fontpath,23),fill=(35,34,32))
    board.save(OUT/'PREVIEW.jpg',quality=94)
except Exception as e:print('Contact sheet:',e,flush=True)
(OUT/'catalog.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('COMPLETE',len(records),flush=True)
