const goals=[10,6,10,10,6,6];
const names=["손바닥 비비기","손등 문지르기","손깍지 끼고 비비기","손가락 마주 잡고 문지르기","엄지 돌려 문지르기","손톱 밑 문지르기"];
const tenth=n=>Math.round(n*10)/10;
export class Round{
  constructor(){this.phase="idle";this.times=goals.map(()=>0);this.took=[];this.index=0;this.elapsed=0;this.grace=0;this.lost=0;this.started=0;this.seen=false;}
  prepare(statuses,now){
    const ready=statuses.every(x=>x==="ready");
    if(this.announcement!=null && now-this.announcement>=.45){this.phase="washing";return null;}
    if(this.announcement==null){
      if(this.lastReady==null || now-this.lastReady>2)this.since=null;
      if(ready){this.since??=now;this.lastReady=now;}
      if(this.since!=null && now-this.since>=3)this.announcement=now;
    }
    return {hands:!ready && now-this.lastReady<=2 && this.lastReady!=null?["ready","ready"]:statuses,progress:this.since==null?0:Math.min(1,(now-this.since)/3),countdown:this.announcement!=null?"START!":null};
  }
  germs(){
    return goals.flatMap((g,i)=>g===6?[...(this.times[i]>=3-1e-9?[(i+1)+"-left"]:[]),...(this.took[i]!=null?[(i+1)+"-right"]:[])]:this.took[i]!=null?[String(i+1)]:[]);
  }
  update(probs,detected,gap){
    const i=this.index,dt=Math.min(gap,.2);
    this.elapsed+=gap;
    this.lost=detected?0:this.lost+gap;
    this.seen ||= detected;
    const top=probs.indexOf(Math.max(...probs));
    let add=0;
    if(top===0){add=Math.min(dt,this.grace);this.grace=Math.max(0,this.grace-gap);}
    else{this.grace=probs[i+1]>=.2?3:0;if(this.grace)add=dt;}
    this.times[i]=Math.min(goals[i],this.times[i]+add);
    if(this.times[i]>=goals[i]-1e-9){
      this.times[i]=goals[i];this.took[i]=tenth(this.elapsed-this.started);this.started=this.elapsed;this.grace=0;
      if(i===5)return this.finish(true,"done");
      this.index++;
    }
    if(this.elapsed>=120 || this.lost>=5)return this.finish(false,this.elapsed>=120?"time":"left");
    return {phase:this.phase,required_step:this.index+1,step_time:this.times[this.index],step_goal:goals[this.index],germs_done:this.germs(),time_left:120-this.elapsed,tracking:this.seen && this.lost<2,counting:this.grace>0};
  }
  finish(success,reason){
    this.phase="finished";
    const steps=goals.map((g,i)=>({step:i+1,name:names[i],sec:tenth(this.times[i]),ratio:this.times[i]/g,took:this.took[i],status:this.took[i]!=null?"done":this.times[i]?"short":"missing"}));
    const done=this.took.length;
    const total=success?Math.round(70+30*Math.min(1,Math.max(0,(120-this.elapsed)/72))):done*10;
    return {phase:this.phase,time_left:Math.max(0,120-this.elapsed),step_goal:goals[this.index],result:{success,reason,total,stars:success?(total>=90?3:total>=80?2:1):0,steps,done_count:done,duration:tenth(this.elapsed),time_limit:120,germs_done:this.germs()}};
  }
}
