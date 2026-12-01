import * as THREE from 'three';
/**
 * Snap a separately loaded textile to actual sofa triangles. Sofa and textile
 * can be nested/rotated around world up. Caller sets desired XZ and rotation.
 * For pillows, optional back contact pushes the object towards the front if
 * needed, then settles onto the seat. Rigid placement, not cloth simulation.
 */
export function snapTextileToSofa(textile,sofa,{support='seat',leanBack=false,clearance=.0015,maxSamples=3200}={}){
  sofa.updateWorldMatrix(true,true);textile.updateWorldMatrix(true,true);
  const canonical=n=>n.toLowerCase().replace(/[^a-z0-9]/g,'');
  const meshes=[];sofa.traverse(o=>{if(o.isMesh)meshes.push(o)});
  const named=(role)=>meshes.filter(o=>{
    const n=canonical(o.name);
    return (role==='seat'?/^seatmodule\d+$/.test(n):role==='arm'?/^armrest\d+$/.test(n):/^fullheightbackmodule\d+$/.test(n));
  });
  const surfaces=named(support);
  if(!surfaces.length)return {ok:false,reason:'No matching support meshes'};
  const up=new THREE.Vector3(0,1,0);
  const front=new THREE.Vector3(0,0,1).transformDirection(sofa.matrixWorld);
  front.y=0;front.normalize();
  const bounds=new THREE.Box3().setFromObject(sofa);
  const span=bounds.getSize(new THREE.Vector3()).length()+1;
  const ray=new THREE.Raycaster();
  const points=[];
  textile.traverse(o=>{
    if(!o.isMesh||!o.geometry.attributes.position)return;
    const a=o.geometry.attributes.position;
    const step=Math.max(1,Math.ceil(a.count/maxSamples));
    let lowest=null;
    for(let i=0;i<a.count;i++){
      const p=new THREE.Vector3().fromBufferAttribute(a,i).applyMatrix4(o.matrixWorld);
      if(!lowest||p.y<lowest.y)lowest=p.clone();
      if(i%step===0)points.push(p);
    }
    if(lowest)points.push(lowest);
  });
  if(!points.length)return {ok:false,reason:'Textile has no mesh vertices'};
  const shift=new THREE.Vector3();
  function cast(origin,direction,targets){
    ray.set(origin,direction);
    const hits=ray.intersectObjects(targets,false);
    return hits[0]?.point;
  }
  if(leanBack&&support==='seat'){
    const back=named('back');let correction=0;
    for(const p of points){
      const hit=cast(p.clone().addScaledVector(front,span),front.clone().negate(),back);
      if(hit)correction=Math.max(correction,hit.clone().sub(p).dot(front)+clearance);
    }
    if(correction>.35)return {ok:false,reason:'Too far inside backrest'};
    if(correction>0){shift.addScaledVector(front,correction);for(const p of points)p.addScaledVector(front,correction);}
  }
  let delta=-Infinity,hits=0;
  for(const p of points){
    const origin=new THREE.Vector3(p.x,bounds.max.y+span,p.z);
    const hit=cast(origin,up.clone().negate(),surfaces);
    if(hit){delta=Math.max(delta,hit.y+clearance-p.y);hits++;}
  }
  if(!hits)return {ok:false,reason:'Outside sofa support'};
  shift.y+=delta;
  const target=textile.getWorldPosition(new THREE.Vector3()).add(shift);
  textile.position.copy(textile.parent?textile.parent.worldToLocal(target):target);
  textile.updateWorldMatrix(true,true);
  return {ok:true,shift:shift.toArray(),sampledSupportHits:hits,sampledVertices:points.length,clearance};
}
