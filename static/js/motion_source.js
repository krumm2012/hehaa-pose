"use strict";
const MotionSource=(()=>{
  const {context,path,disk,text,body2d,colors,side,links}=MotionScene;
  const edge=[["butt_cap","throat"],["throat","frame_left"],["throat","frame_right"],
              ["frame_left","head_top"],["frame_right","head_top"]];
  const gripView=mode=>mode==="grip"?"front":mode==="mirrorGrip"?"back":null;
  function bounds(frame,rect,mode){
    if(mode==="both")return rect;
    const key=mode==="back"?"back":"front";
    const points=[...Object.values(frame.body[key]),...Object.values(frame.observations[key])];
    if(!points.length)return null;
    const pad=(rect[3]-rect[1])*.044;
    const x=points.map(p=>p[0]),y=points.map(p=>p[1]);
    return [Math.min(...x)-pad,Math.min(...y)-pad,Math.max(...x)+pad,Math.max(...y)+pad];
  }
  function overlay(ctx,frame,key,layer,convert,racketNames,only,close){
    const obs=frame.observations[key],b=frame.body[key];
    const radius=close?5:2.8;
    if(layer==="both"||layer==="observed"){
      body2d(ctx,b,convert,.96);
      for(const [a,z] of edge)if(obs[a]&&obs[z])path(ctx,[convert(obs[a]),convert(obs[z])],"#f993d4",2);
      for(const p of Object.values(obs))disk(ctx,convert(p),radius,"#ff85d0","#481a3b");
    }
    if(layer==="both"||layer==="projected"){
      const inferred=new Set(frame.estimated);
      if(frame.racket?.mode==="anchored")racketNames.forEach(k=>inferred.add(k));
      const pts=Object.fromEntries(Object.entries(frame.reprojected[key]||{}).filter(([k])=>!only||!inferred.has(k)));
      const tint=k=>inferred.has(k)?colors.estimate:racketNames.includes(k)?colors.paired:side(k);
      for(const [a,z] of [...links,...edge]){
        if(!pts[a]||!pts[z])continue;
        path(ctx,[convert(pts[a]),convert(pts[z])],tint(z),1.6,[4,4]);
      }
      const wrist=frame.racket?.wrist;
      if(close&&pts[wrist]&&pts.grip_center)path(ctx,[convert(pts[wrist]),convert(pts.grip_center)],"#fff",1.5,[3,3]);
      for(const [k,p] of Object.entries(pts)){
        disk(ctx,convert(p),radius+1.6,null,"#10262cbb",3.4);
        disk(ctx,convert(p),radius+1.6,null,tint(k),1.8);
      }
    }
  }
  function draw(canvas,report,index,image,mode,layer,only,focus){
    const {ctx,w,h}=context(canvas), frame=report.frames[index],raw=report.meta.preview.original_pixels;
    const close=gripView(mode),rect=close?report.images[index].grips[close]?.rect:report.meta.preview.rect;
    if(!w||!h)return;
    if(!rect){text(ctx,"本帧没有该视角的握拍观测",w/2,h/2);return;}
    if(!image?.naturalWidth){text(ctx,image?"画面无法解码":"正在解码同帧画面",w/2,h/2);return;}
    const box=close?rect:bounds(frame,rect,mode);
    if(!box){text(ctx,"本帧缺少可定位的观测",w/2,h/2);return;}
    const [x,y,X,Y]=box,k=Math.min(w/(X-x),h/(Y-y));
    const convert=p=>[w/2+(p[0]-(x+X)/2)*k,h/2+(p[1]-(y+Y)/2)*k];
    const [dx,dy]=convert(rect);
    const rw=(rect[2]-rect[0])*k,rh=(rect[3]-rect[1])*k;
    ctx.drawImage(image,dx,dy,rw,rh);
    ctx.save();ctx.beginPath();ctx.rect(dx,dy,rw,rh);ctx.clip();
    if(raw&&layer!=="clean"){
      for(const key of ["front","back"]){
        if(mode!=="both"&&key!==(close||mode))continue;
        overlay(ctx,frame,key,layer,convert,report.meta.racket_points,only,!!close);
        if(focus&&frame.body[key][focus]&&frame.joints[focus]&&!frame.estimated.includes(focus)){
          const p=convert(frame.body[key][focus]);
          disk(ctx,p,10,null,"#162c36",4);disk(ctx,p,10,null,key==="front"?colors.paired:colors.left,2.5);
        }
      }
    }
    ctx.restore();
  }
  // Keep only the current neighbourhood decoded. A stale image may never be
  // paired with the newly requested skeleton while scrubbing.
  function loader(report,ready){
    const cache=new Map();
    let wanted=-1,close;
    function get(i){
      if(!cache.has(i)){
        const img=new Image();
        img.onload=img.onerror=()=>{if(wanted===i&&cache.get(i)===img)ready();};
        const entry=close?report.images[i].grips[close]:report.images[i];
        if(!entry)return null;
        img.src="data:image/jpeg;base64,"+entry.jpeg;
        cache.set(i,img);
      }
      return cache.get(i);
    }
    return (index,mode)=>{
      if(gripView(mode)!==close){cache.clear();close=gripView(mode);}
      wanted=index;
      for(const i of cache.keys())if(i<index-2||i>index+5)cache.delete(i);
      const image=get(index);
      for(let i=index+1;i<=Math.min(index+4,report.images.length-1);i++)get(i);
      return image?.complete?image:null;
    };
  }
  return {draw,loader};
})();
