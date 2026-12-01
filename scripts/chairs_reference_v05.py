"""FORMA CHAIRS REFERENCE STUDY V05: four independently reference-rebuilt editable furniture assets.
Run with Blender 4.x: blender -b --factory-startup --python-exit-code 1 --python scripts/chairs_reference_v05.py
Z up in Blender, metre units. GLB export is Y up. No external mesh or texture dependencies.
"""
import bpy, math, os, json
import numpy as np
from pathlib import Path
from mathutils import Vector
from math import sin,cos,pi,sqrt
OUT=Path(os.environ.get("FORMA_OUTPUT","output/chairs-reference-v05")).resolve()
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
# Reference rebuild: dimensions in metres, front is -Y.
# Joy https://www.bonaldo.com/en/product/joy
# Grace https://www.poliform.it/en/products/grace/
# CH24 https://www.carlhansen.com/en/collection/chairs/dining-chairs/ch24
# Bok https://ethnicraft.com/gb/en/p/10151490/bok-dining-chair
def smooth_curve(x, keys):
    xp=np.asarray([k[0] for k in keys]);yp=np.asarray([k[1] for k in keys])
    idx=np.clip(np.searchsorted(xp,x,side='right')-1,0,len(xp)-2)
    t=(x-xp[idx])/(xp[idx+1]-xp[idx]);t=np.clip(t,0,1);t=t*t*(3-2*t)
    return yp[idx]*(1-t)+yp[idx+1]*t
def upholstered_wrap(name,style,mat):
    # A closed volume swept along a continuous horizontal centre line.
    # Rounded longitudinal endcaps; no bevel on a collapsing double surface.
    q=np.linspace(-1,1,161); rings=[]
    theta=np.linspace(0,2*pi,80,endpoint=False)
    def curves(u):
        v=abs(u)
        if style=='joy':
            # Joy, not the Miss Joy armchair: broad wings at upper back,
            # with the lower edge rising progressively away from the seat.
            top=.798-.055*v**2-.024*v**6
            bottom=.452+.018*v**2+.167*v**3.2
            x=.247*np.sin(u*1.22)/np.sin(1.22)
            y=.234-.325*v**2.05
            thickness=.051+.012*(1-v*v)
        else:
            # Grace armchair: tall central back, smooth shoulder transition,
            # front end slopes down into the seat, rather than a square arm tip.
            shoulder=1/(1+np.exp(-18*(v-.61)))
            top=.811-.027*v*v-.124*shoulder-.153*v**10
            bottom=.433+.006*v*v
            x=.246*np.sin(u*1.25)/np.sin(1.25)
            y=.235-.419*v**2.0
            thickness=.046+.009*(1-v*v)
        return x,y,top,bottom,thickness
    for u in q:
        x,y,top,bottom,t=curves(u)
        p=np.asarray(curves(u+.0001)[:2]);m=np.asarray(curves(u-.0001)[:2])
        tangent=p-m;n=np.array([-tangent[1],tangent[0]])
        n/=max(np.linalg.norm(n),1e-9)
        # Ellipsoidal, progressively rounded tips; vertical profile remains a
        # real padded solid with a broad front and rear face.
        f=min(1.,max(0.,(1-abs(u))/.075))
        cap=max(.025,np.sqrt(max(0.,1-(1-f)**2)))
        h=(top-bottom)/2;mid=(top+bottom)/2
        k=np.sign(np.sin(theta))*np.abs(np.sin(theta))**.56
        j=np.sign(np.cos(theta))*np.abs(np.cos(theta))**.77
        zz=mid+h*cap*k
        tilt=(zz-mid)*(.12 if style=='joy' else .17)
        r=t*.5*cap*j*(1-.08*np.abs(k))
        xx=x+n[0]*r
        yy=y+n[1]*r+tilt
        rings.append(np.stack((xx,yy,zz),axis=1))
    ob=loft(name,rings,mat,'length')
    # Loop UV mapping with seam at the bottom, cloth texture at furniture scale.
    uv=ob.data.uv_layers.active
    if uv:
        for p in ob.data.polygons:
            for li in p.loop_indices:
                idx=ob.data.loops[li].vertex_index
                if idx<len(q)*len(theta):
                    row=idx//len(theta);col=idx%len(theta)
                    ids=[ob.data.loops[j].vertex_index%len(theta) for j in p.loop_indices]
                    seam=max(ids)-min(ids)>len(theta)/2
                    uv.data[li].uv=(row/(len(q)-1)*2.1,(col+len(theta) if seam and col<len(theta)/2 else col)/len(theta)*1.05)
    # A discreet upholstery seam follows the rear/top edge of the actual padded volume.
    seampts=[]
    for i in range(2,len(rings)-2):
        ring=rings[i];idx=int(len(theta)*.125)
        seampts.append(tuple(ring[idx]))
    tube('Tailored back seam',seampts,.00075,mat,steps=190,n=8)
    return ob
def perimeter_frame(w,d,z,mat,cy=0):
    # Solid wood apron with a shaped, continuous exterior and a flat seat bed.
    xy=np.array(superellipse(w,d,144,3.05));rings=[]
    for dz,sc in [(-.022,.92),(-.019,.96),(-.013,.987),(-.004,1),(.004,1),(.009,.98),(.012,.95)]:
        a=xy*sc
        rings.append(np.c_[a[:,0],a[:,1]+cy,np.full(len(a),z+dz)])
    return loft('Continuous shaped solid wood seat base',rings,mat,'surface')
def custom_legs(w,d,z,mat,splay=.025):
    for i,(sx,sy) in enumerate([(-1,-1),(1,-1),(-1,1),(1,1)]):
        x=sx*w*.36;y=sy*d*.35
        leg('Tapered solid timber leg '+str(i),(x+sx*splay,y+sy*splay,0),(x,y,z+.019),mat,.0125,.020,True)
def fuse(name,objects,mat,voxel=.0018):
    # Join overlapping mortise regions into one editable, closed sculpted timber mesh.
    for q in objects[1:]:
        parts.remove(q)
    select(objects);bpy.ops.object.join();ob=bpy.context.object
    ob.name=name
    ob.data.remesh_voxel_size=voxel
    bpy.ops.object.voxel_remesh()
    sm=ob.modifiers.new('Soft cabinetmaker transition','SMOOTH');sm.factor=.65;sm.iterations=12
    bpy.ops.object.modifier_apply(modifier=sm.name)
    dec=ob.modifiers.new('Efficient timber topology','DECIMATE');dec.ratio=.55
    bpy.ops.object.modifier_apply(modifier=dec.name)
    ob.data.materials.clear();ob.data.materials.append(MAT[mat])
    for p in ob.data.polygons:p.use_smooth=True
    uv=ob.data.uv_layers.active or ob.data.uv_layers.new(name='UVMap')
    for p in ob.data.polygons:
        for li in p.loop_indices:
            v=ob.data.vertices[ob.data.loops[li].vertex_index].co
            # Grain follows rear uprights; cross rail receives horizontal grain.
            if v.z>.67:uv.data[li].uv=(v.x*2.1+.5,v.z*3.0)
            else:uv.data[li].uv=(v.z*1.45,v.x*2.7+.5)
    return ob
def timber_crest(name,points,mat,height,depth):
    path=interp(points,89);rings=[]
    for i,c in enumerate(path):
        f=i/(len(path)-1);q=abs(2*f-1)
        tangent=path[min(i+1,len(path)-1)]-path[max(0,i-1)]
        n=np.array([-tangent[1],tangent[0],0.]);n/=max(np.linalg.norm(n),1e-9)
        h=height*(1-.14*q);d=depth*(1+.12*q)
        edge=min(1.,i/8,(len(path)-1-i)/8);h*=.68+.32*edge;d*=.62+.38*edge
        ring=[]
        for t in np.linspace(0,2*pi,36,endpoint=False):
            ring.append(c+n*(d/2*math.copysign(abs(cos(t))**.76,cos(t)))+np.array([0,0,h/2*math.copysign(abs(sin(t))**.76,sin(t))]))
        rings.append(ring)
    return loft(name,rings,mat,'length')
def exact_dimensions(target):
    # Normalize the three measured outside dimensions while retaining floor-centred geometry.
    xyz=np.array([tuple(v.co) for o in parts for v in o.data.vertices]);lo=xyz.min(axis=0);hi=xyz.max(axis=0)
    fac=np.array(target)/(hi-lo)
    for o in parts:
        for v in o.data.vertices:v.co=Vector(tuple((np.array(v.co)-lo)*fac+lo))
        o.data.update()
# JOY: 550 x 550 x 800. Full upholstered wrap, no separate square back.
start('01_joy','Joy')
material('Joy wine fabric',(.24,.037,.048),.82,'linen')
custom_legs(.51,.49,.410,'Smoked oak',.028)
perimeter_frame(.515,.50,.427,'Smoked oak',-.008)
seat('Separate fitted seat pad',.504,.488,.439,.051,'Joy wine fabric',3.1,cy=-.016,crown=.007)
upholstered_wrap('Enveloping back with raised open wing underside','joy','Joy wine fabric')
exact_dimensions((.55,.55,.80));finish('01_joy','Joy','Dorian')
# GRACE: 535 x 540 x 815 armchair version. Sloping padded arms, solid wood base only.
start('04_grace','Grace')
custom_legs(.50,.48,.400,'Smoked oak',.028)
perimeter_frame(.507,.49,.416,'Smoked oak',-.008)
seat('Low tailored seat pad',.49,.48,.431,.048,'Oat linen',3.0,cy=-.025,crown=.004)
upholstered_wrap('Single padded back and sloping arm shell','grace','Oat linen')
exact_dimensions((.535,.540,.815));finish('04_grace','Grace','Neo Concorde')
# CH24: 550 x 510 x 760, continuous rear legs, ring and true envelope-pattern seat.
start('08_ch24','CH24 Wishbone')
for sx in (-1,1):
    tube('Front leg with rounded seat horn '+str(sx),[(sx*.226,-.228,0),(sx*.217,-.205,.30),(sx*.219,-.192,.433),(sx*.219,-.192,.443),(sx*.219,-.192,.447)],[.011,.018,.019,.012,.003],'Oak',steps=50,n=24,foot=True)
    tube('Continuous steam bent rear leg '+str(sx),[(sx*.221,.225,0),(sx*.196,.184,.40),(sx*.202,.191,.49),(sx*.218,.162,.63),(sx*.236,.118,.716)],[.013,.021,.025,.022,.017],'Oak',steps=70,n=24,foot=True)
# Arm rail central arc and the Y tips share exact 3D connection coordinates.
railpts=[(-.250,-.106,.690),(-.254,.020,.700),(-.236,.118,.716),(-.155,.204,.735),(-.085,.231,.738),(0,.243,.740),(.085,.231,.738),(.155,.204,.735),(.236,.118,.716),(.254,.020,.700),(.250,-.106,.690)]
tube('One steam bent horseshoe rail',railpts,[.015,.018,.020,.020,.020,.020,.020,.020,.020,.018,.015],'Oak',steps=110,n=28,flat=.80)
fork=[]
fork.append(tube('Y central trunk',[(0,.178,.427),(0,.192,.515),(0,.203,.565)],[.019,.017,.015],'Oak',steps=30,flat=.70))
for sx in (-1,1):
    fork.append(tube('Y branch '+str(sx),[(0,.203,.555),(sx*.035,.212,.627),(sx*.062,.226,.685),(sx*.085,.231,.738)],[.015,.013,.012,.012],'Oak',steps=36,flat=.70))
fuse('Solid Y back splat, joined at both arm rail contacts',fork,'Oak',.0015)
for i,(p,q) in enumerate([((-.216,-.192,.422),(.216,-.192,.422)),((-.196,.184,.422),(.196,.184,.422)),((-.216,-.192,.422),(-.196,.184,.422)),((.216,-.192,.422),(.196,.184,.422))]):
    tube('Seat rail '+str(i),[p,q],.015,'Oak',steps=12,n=20)
# Lower structural stretchers visible in the actual side and rear views.
for i,(p,q) in enumerate([((-.218,-.213,.263),(-.208,.207,.235)),((.218,-.213,.263),(.208,.207,.235)),((-.208,.207,.235),(.208,.207,.235)),((-.218,-.213,.235),(.218,-.213,.235))]):
    tube('Lower solid timber stretcher '+str(i),[p,q],.014,'Oak',steps=10,n=20,flat=.82)
# Envelope seat: four sectors, thin papercord turns wrapped over the four edge rails.
# A shallow saddle and adjacent strands approximate the traditional envelope pattern.
A=.193;B=.173;cord=.00138
for i,mul in enumerate([.91,.965,1.025,1.075]):
    material('Cord shade '+str(i),(.62*mul,.43*mul,.22*mul),.86,'cord')
def zcord(x,y):
    return .444-.007*(1-min(1,abs(x)/A))*(1-min(1,abs(y)/B))
for sy in (-1,1):
    for i,x in enumerate(np.linspace(-A+cord,A-cord,138)):
        edge=sy*B;inner=sy*min(B-.003,B*abs(x)/A+.0015)
        outer=(-.192 if sy<0 else .184)
        pts=[(x,outer+sy*.008,.417),(x,outer+sy*.013,.429),(x,outer,.440),(x,edge,.444),(x,(edge+inner)/2,zcord(x,(edge+inner)/2)),(x,inner,zcord(x,inner))]
        tube('Envelope longitudinal %s %03d'%(sy,i),pts,cord,'Cord shade '+str((i*7+(sy+1))%4),steps=22,n=10)
for sx in (-1,1):
    for i,y in enumerate(np.linspace(-B+cord,B-cord,123)):
        edge=sx*A;inner=sx*min(A-.003,A*abs(y)/B+.0015)
        outer=sx*(.216-(y+.192)/.376*.020)
        pts=[(outer+sx*.008,y,.417),(outer+sx*.013,y,.429),(outer,y,.440),(edge,y,.444),((edge+inner)/2,y,zcord((edge+inner)/2,y)),(inner,y,zcord(inner,y)-.0006)]
        tube('Envelope transverse %s %03d'%(sx,i),pts,cord,'Cord shade '+str((i*3+(sx+1))%4),steps=22,n=10)
cords=[o for o in parts if o.name.startswith('Envelope ')]
for q in cords[1:]:parts.remove(q)
select(cords);bpy.ops.object.join();bpy.context.object.name='Four envelope weave sectors - individual cord geometry'
exact_dimensions((.55,.51,.76));finish('08_ch24','CH24 Wishbone','Papelito')
# BOK: 500 x 540 x 760. Sculpted crescent crest and continuous angled uprights.
start('11_bok','Bok')
wood=[]
for sx in (-1,1):
    wood.append(tube('Continuous swept rear leg '+str(sx),[(sx*.220,.255,0),(sx*.202,.145,.395),(sx*.212,.105,.585),(sx*.226,.066,.655),(sx*.234,.044,.700)],[.013,.020,.023,.025,.019],'Oak',steps=66,n=28,flat=.86,foot=True))
    leg('Slender front leg '+str(sx),(sx*.213,-.257,0),(sx*.197,-.176,.422),'Oak',.013,.026,False)
    tube('Tapered underseat side join '+str(sx),[(sx*.197,-.176,.402),(sx*.203,-.025,.391),(sx*.202,.145,.397)],[.021,.017,.022],'Oak',steps=42,n=24,flat=.84)
wood.append(timber_crest('Wide sculptural bent oak back',[(-.242,-.025,.710),(-.235,.040,.714),(-.203,.139,.721),(-.12,.211,.725),(0,.237,.730),(.12,.211,.725),(.203,.139,.721),(.235,.040,.714),(.242,-.025,.710)],'Oak',.093,.035))
fuse('Sculpted crescent and rear legs - continuous flush joints',wood,'Oak',.00095)
tube('Front structural cross rail',[(-.197,-.176,.399),(0,-.17,.396),(.197,-.176,.399)],[.024,.018,.024],'Oak',steps=36,flat=.78)
seat('Thin sculpted solid oak seat',.475,.465,.418,.022,'Oak',2.75,cy=-.022,crown=.005,soft=False)
exact_dimensions((.50,.54,.76));finish('11_bok','Bok','Papelito / Neo Concorde')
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
scene.render.engine='CYCLES';scene.cycles.samples=128;scene.cycles.use_denoising=False;scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.018;scene.render.resolution_x=800;scene.render.resolution_y=800;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.view_settings.view_transform='AgX'
# Save the complete native file before rendering so it survives render failures.
def layout():
    for i,(col,obs,dim,key) in enumerate(collections):
        col.hide_render=False;col.hide_viewport=False
        delta=Vector(((i%2-.5)*1.25,(i//2-.5)*1.35,0))
        for ob in obs:ob.location+=delta
    cam.location=(6,-8,6);aim(cam,(0,0,.40));cam.data.ortho_scale=3.6
    select([collections[0][1][0]])
layout();bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'FORMA_CHAIRS_REFERENCE_V05.blend'))
(OUT/'catalog.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('MASTER FILE AND CATALOG SAVED; RENDERING WITHOUT OIDN',flush=True)
# Restore each asset to its own floor-centred position for individual studio shots.
for i,(col,obs,dim,key) in enumerate(collections):
    delta=Vector(((i%2-.5)*1.25,(i//2-.5)*1.35,0))
    for ob in obs:ob.location-=delta
for col,_,_,_ in collections:col.hide_render=True
for col,obs,dim,key in collections:
    col.hide_render=False;cam.location=(1.7,-2.5,1.6);aim(cam,(0,0,float(dim[2])*.51));cam.data.ortho_scale=max(float(dim[2])*1.27,float(dim[0])*1.55)
    for view,pos in [('perspective',(1.7,-2.5,1.6)),('front',(0,-3,.45)),('side',(3,0,.45)),('rear',(-1.7,2.5,1.6)),('detail',(1.45,-2.1,1.45))]:
        cam.location=pos
        if view=='detail':
            aim(cam,(0,.03,.53 if key!='11_bok' else .64));cam.data.ortho_scale=.64
        else:
            aim(cam,(0,0,float(dim[2])*.51));cam.data.ortho_scale=max(float(dim[2])*1.27,float(dim[0])*1.55)
        scene.render.filepath=str(OUT/'renders'/(key+'_'+view+'.png'));bpy.ops.render.render(write_still=True)
    col.hide_render=True;print('RENDERED',key,flush=True)
# Rebuild the master scene and a contact sheet.
layout()
try:
    from PIL import Image,ImageDraw,ImageFont
    board=Image.new('RGB',(1800,1970),(235,233,228));d=ImageDraw.Draw(board)
    fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    d.text((32,20),'FORMA / REFERENCE STUDIES V05',font=ImageFont.truetype(fontpath,36),fill=(35,34,32))
    for i,r in enumerate(records):
        y=90+i*465;d.text((25,y),r['name'],font=ImageFont.truetype(fontpath,26),fill=(35,34,32))
        for j,view in enumerate(['perspective','front','side','rear']):
            im=Image.open(OUT/'renders'/(r['id']+'_'+view+'.png')).convert('RGB');im.thumbnail((425,425))
            x=25+j*440;board.paste(im,(x,y+35))
    board.save(OUT/'PREVIEW.jpg',quality=94)
except Exception as e:print('Contact sheet:',e,flush=True)
(OUT/'catalog.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('COMPLETE',len(records),flush=True)
