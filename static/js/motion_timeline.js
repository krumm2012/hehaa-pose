"use strict";
// Every index here is a journal position. Only frame_id is a source frame.
const MotionTimeline=(()=>{
  const clamp=(n,min,max)=>Math.max(min,Math.min(max,n));
  const contains=(event,frame)=>frame.frame_id>=event.start_frame&&frame.frame_id<=event.end_frame;
  const contact=(frames,event)=>event&&!event.is_shadow_swing&&Number.isInteger(event.contact_frame)
    ?frames.findIndex(f=>f.frame_id===event.contact_frame):-1;
  function extent(frames,event){
    if(!event)return [0,frames.length-1];
    const start=frames.findIndex(f=>contains(event,f));
    if(start<0)return null;
    let end=start;
    while(end+1<frames.length&&contains(event,frames[end+1]))end++;
    return [start,end];
  }
  function preferred(frames,events,event){
    const [lo,hi]=extent(frames,event);
    const chosen=(event?[event]:events).map(e=>contact(frames,e)).filter(i=>i>=0);
    return chosen.find(i=>frames[i].racket?.mode==="stereo")
      ??chosen.find(i=>frames[i].racket)
      ??chosen[0]??nextStereo(frames,lo-1,lo,hi)??lo;
  }
  function nextStereo(frames,index,lo,hi,added=false){
    for(let step=1;step<=hi-lo+1;step++){
      const i=lo+(index-lo+step)%(hi-lo+1);
      if(frames[i].racket?.mode==="stereo"&&(!added||frames[i].before?.mode!=="stereo"))return i;
    }
    return null;
  }
  function coverage(frames,lo,hi){
    const out={before:0,reuse:0,stereo:0,oldLinks:0,links:0};
    for(let i=lo;i<=hi;i++){
      const f=frames[i];
      if(f.before?.mode==="stereo")out.before++;
      if(f.reuse_mode==="stereo")out.reuse++;
      if(f.racket?.mode==="stereo")out.stereo++;
      if(i>lo&&f.before?.trail_link)out.oldLinks++;
      if(i>lo&&f.display_link)out.links++;
    }
    return out;
  }
  function continuous(frames,a,b){
    if(!Number.isFinite(frames[a]?.pts)||!Number.isFinite(frames[b]?.pts))return false;
    for(let i=Math.min(a,b)+1;i<=Math.max(a,b);i++)
      if(!frames[i].continuous||frames[i].frame_id!==frames[i-1].frame_id+1||
         !Number.isFinite(frames[i].pts)||!(frames[i].pts>frames[i-1].pts))return false;
    return true;
  }
  function poseCoverage(frames,lo,hi,baseline="before"){
    const result={};
    for(const phase of ["before","after"]){
      let skeleton=0,arm=0,links=0;
      const key=phase==="before"?baseline:phase;
      for(let i=lo;i<=hi;i++){
        const q=frames[i].pose_review[key];
        if(q.torso>=3)skeleton++;
        if(q.arm)arm++;
        if(q.arm&&i>lo&&frames[i-1].pose_review[key].arm&&continuous(frames,i-1,i))links++;
      }
      result[phase]={skeleton,arm,links};
    }
    return result;
  }
  function nextArm(frames,index,lo,hi,baseline="before"){
    for(let step=1;step<=hi-lo+1;step++){
      const i=lo+(index-lo+step)%(hi-lo+1);
      const q=frames[i].pose_review;
      if(q?.after.arm&&!q[baseline].arm)return i;
    }
    return null;
  }
  function nextGap(frames,index,lo,hi){
    for(let step=1;step<=hi-lo+1;step++){
      const i=lo+(index-lo+step)%(hi-lo+1);
      if(frames[i].pose_review?.after.arm===false&&
         (i===lo||frames[i-1].pose_review.after.arm||!continuous(frames,i-1,i)))return i;
    }
    return null;
  }
  function wristTrail(frames,index,lo,hand,prior=false){
    const path=[],key=hand+"_wrist";
    for(let i=index;i>=Math.max(lo,index-14);i--){
      const f=frames[i];
      if(!f.pose_review?.after.arm||!f.joints[key]||f.estimated.includes(key)||
         !continuous(frames,i,Math.min(index,i+1))||frames[index].pts-f.pts>.48)break;
      path.push(prior&&f.pose_review.wrist_adjustment?.before_m||f.joints[key]);
    }
    return path;
  }
  function match(frames,index,active,reference){
    if(!active||!reference||reference===active||!contains(active,frames[index]))return null;
    const a=contact(frames,active),b=contact(frames,reference);
    if(!continuous(frames,a,index)||!continuous(frames,b,b))return null;
    const delta=frames[index].pts-frames[a].pts;
    let best=b, tolerance=.000001;
    const step=delta<0?-1:1;
    for(let i=b+step;frames[i]&&contains(reference,frames[i]);i+=step){
      if(!continuous(frames,i-step,i))break;
      const dt=frames[i].pts-frames[b].pts;
      tolerance=Math.min(.05,Math.abs(frames[i].pts-frames[i-step].pts)*.51);
      if(Math.abs(dt-delta)<Math.abs(frames[best].pts-frames[b].pts-delta))best=i;
      if(Math.abs(dt)>=Math.abs(delta))break;
    }
    const drift=frames[best].pts-frames[b].pts-delta;
    return Math.abs(drift)<=tolerance?{index:best,drift}:null;
  }
  function delay(previous,next){
    // A fixed UI tick is only for untimed pictures. Never use it for matching or analysis.
    return previous&&next&&Number.isFinite(previous.pts)&&Number.isFinite(next.pts)&&
      next.pts>previous.pts?(next.pts-previous.pts)*1000:40;
  }
  return {clamp,contains,contact,extent,preferred,nextStereo,coverage,continuous,match,delay,
          nextArm,nextGap,poseCoverage,wristTrail};
})();
if(typeof module!=="undefined")module.exports=MotionTimeline;
