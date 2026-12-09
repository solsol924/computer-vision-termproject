const sub = (a,b) => a.map((x,i)=>x-b[i]);
const dot = (a,b) => a.reduce((v,x,i)=>v+x*b[i],0);
const norm = a => Math.hypot(...a);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const joints = [[1,2,4],[5,6,8],[9,10,12],[13,14,16],[17,18,20]];
export function status(hand,score,side,aspect){
  if(!hand) return "missing";
  if(hand.some(([x,y])=>Math.min(x,y)<.012 || Math.max(x,y)>.988)) return "frame";
  const p=hand.map(([x,y,z])=>[x,y*aspect,z]);
  const width=norm(sub(p[5],p[17]));
  if(width<.045 || score<.65) return "unclear";
  const n=cross(sub(p[5],p[0]),sub(p[17],p[0]));
  if(n[2]*(side?-1:1)<.55*Math.max(norm(n),1e-6)) return "face";
  const axis=sub(p[9],p[0]);
  for(const [m,j,t] of joints.slice(1)){
    const a=sub(p[j],p[m]), b=sub(p[t],p[j]);
    if(dot(a,b)<.48*norm(a)*norm(b) || dot(sub(p[t],p[m]),axis)<.36*width*Math.max(norm(axis),1e-6)) return "spread";
  }
  return norm(sub(p[4],p[2]))<.27*width || norm(sub(p[4],p[5]))<.43*width ? "spread":"ready";
}
export class Features {
  constructor(){this.last=[null,null];this.gaps=[0,0];this.previous=new Float32Array(126);this.window=[];}
  append(observed){
    const hands=observed.map((hand,i)=>{
      if(hand){this.last[i]=hand;this.gaps[i]=0;return hand;}
      return ++this.gaps[i]<=5 ? this.last[i]:null;
    });
    const valid=hands.filter(Boolean);
    const origin=[0,1,2].map(i=>valid.reduce((s,h)=>s+h[0][i],0)/(valid.length||1));
    let scale=valid.reduce((s,h)=>s+norm(sub(h[9],h[0])),0)/(valid.length||1);
    if(scale<1e-6) scale=1;
    const normalized=hands.map(h=>h?.map(p=>sub(p,origin).map(x=>x/scale)));
    const coords=normalized.flatMap(h=>h?h.flat():Array(63).fill(0));
    const distances=[4,8,9,12,16,20].map(k=>valid.length===2?norm(sub(normalized[0][k],normalized[1][k])):-1);
    const angles=normalized.flatMap(h=>joints.map(([a,b,c])=>{
      if(!h) return 0;
      const u=sub(h[a],h[b]),v=sub(h[c],h[b]);
      return Math.max(-1,Math.min(1,dot(u,v)/(norm(u)*norm(v)+1e-6)));
    }));
    const normals=normalized.map((h,i)=>{
      if(!h) return [0,0,0];
      const v=cross(sub(h[i?5:17],h[0]),sub(h[i?17:5],h[0]));
      return norm(v)>1e-6?v.map(x=>x/norm(v)):[0,0,0];
    });
    const velocity=coords.map((x,i)=>x-this.previous[i]);
    this.previous.set(coords);
    this.window.push([...coords,...distances,...angles,...normals.flat(),dot(...normals),...velocity]);
    if(this.window.length>30)this.window.shift();
    return this.window.length===30?new Float32Array(this.window.flat()):null;
  }
}
