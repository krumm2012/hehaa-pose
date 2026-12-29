/* Offline camera-space renderer. All reconstructed points are in metres, +Z down. */
"use strict";
const MotionScene = (() => {
  const colors = {left:"#62d9ed",right:"#ff9c70",core:"#d8e6e3",paired:"#bcf883",estimate:"#f8cc76",ghost:"#c5b6ff"};
  const limbs = [["shoulder","elbow"],["elbow","wrist"],["hip","knee"],["knee","ankle"]];
  const links = [["left_hip","right_hip"],["left_shoulder","right_shoulder"],
    ["left_shoulder","left_hip"],["right_shoulder","right_hip"]];
  for (const s of ["left_","right_"]) for(const [a,b] of limbs) links.push([s+a,s+b]);
  const presets = {oblique:[-.59,.24],front:[0,.025],left:[Math.PI/2,.03],right:[-Math.PI/2,.03],
                   back:[Math.PI,.025],top:[0,Math.PI/2]};
  const mid=(a,b)=>a.map((x,i)=>(x+b[i])/2);
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const along=(a,b,t)=>a.map((x,i)=>x+t*b[i]);
  const average=points=>points[0].map((_,i)=>points.reduce((sum,p)=>sum+p[i],0)/points.length);
  const side=k=>k.startsWith("left_")?colors.left:k.startsWith("right_")?colors.right:colors.core;
  const racketColor=r=>r.mode==="stereo"?colors.paired:colors.estimate;
  function context(canvas){
    const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(2,window.devicePixelRatio||1);
    const width=Math.round(w*d),height=Math.round(h*d);
    if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
    const ctx=canvas.getContext("2d");
    ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);
    ctx.lineCap="round";ctx.lineJoin="round";
    return {ctx,w,h};
  }
  function path(ctx,points,color,width=1,dashes=[]){
    if(points.length<2)return;
    ctx.beginPath();ctx.moveTo(points[0][0],points[0][1]);
    for(const p of points.slice(1))ctx.lineTo(p[0],p[1]);
    ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dashes);ctx.stroke();ctx.setLineDash([]);
  }
  function disk(ctx,p,r,color,border,line=1){
    ctx.beginPath();ctx.arc(p[0],p[1],r,0,2*Math.PI);
    if(color){ctx.fillStyle=color;ctx.fill();}
    if(border){ctx.strokeStyle=border;ctx.lineWidth=line;ctx.stroke();}
  }
  function text(ctx,message,x,y,color="#c2d6d6",size=12,align="center"){
    ctx.fillStyle=color;ctx.font="500 "+size+"px system-ui,sans-serif";ctx.textAlign=align;
    ctx.fillText(message,x,y);
  }
  function projector(origin,view,w,h){
    const [a,t]=view.angles, c=Math.cos(a),s=Math.sin(a),ct=Math.cos(t),st=Math.sin(t);
    const scale=Math.min(w/2.65,h/2.14)*view.zoom;
    return p=>{
      const [x,y,z]=sub(p,origin);
      const depth=(s*x+c*y)*ct-z*st, k=scale*7/Math.max(3,7-depth);
      return [w/2+(c*x-s*y)*k,h*.505+((s*x+c*y)*st+z*ct)*k,depth,k];
    };
  }
  function center(frames){
    const hips=frames.flatMap(f=>[f.joints.left_hip,f.joints.right_hip]).filter(Boolean);
    const anchors=hips.length?hips:frames.flatMap(f=>Object.values(f.joints));
    if(!anchors.length)return [0,0,-.95];
    const [x,y,z]=average(anchors);
    return [x,y,Math.min(-.65,z*1.06)];
  }
  function court(ctx,proj,origin,geometry,w,h){
    const bg=ctx.createRadialGradient(w*.5,h*.42,4,w*.5,h*.44,Math.max(w,h)*.68);
    bg.addColorStop(0,"#1a4147");bg.addColorStop(1,"#0b2029");
    ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
    const [x,y]=origin;
    for(let k=-10;k<=10;k++){
      const xx=Math.round(x*2)/2+k*.5, yy=Math.round(y*2)/2+k*.5;
      const color=k%2?"#4d8a8d26":"#71b6ad36";
      path(ctx,[proj([xx,y-4,0]),proj([xx,y+4,0])],color);
      path(ctx,[proj([x-4,yy,0]),proj([x+4,yy,0])],color);
    }
    const floor=geometry.calibration?.footprint_m;
    if(floor){
      const corners=floor.map(p=>proj([...p,0]));
      ctx.beginPath();for(const p of corners)ctx.lineTo(...p.slice(0,2));ctx.closePath();
      ctx.fillStyle="#39b89c12";ctx.fill();
      path(ctx,[...corners,corners[0]],"#84c2b87a",1.4);
    }
    // Orientation aid uses the actual projected axes, even after an orbit.
    const base=[42,h-38], p0=proj(origin);
    for(const [offset,label,color] of [[[1,0,0],"X",colors.right],[[0,1,0],"Y",colors.left],[[0,0,-1],"↑",colors.paired]]){
      const end=proj(along(origin,offset,.1));
      const v=sub(end,p0).slice(0,2).map(q=>q/p0[3]*196);
      if(Math.hypot(...v)<5)continue;
      path(ctx,[base,along(base,v,1)],color,1.6);
      text(ctx,label,...along(base,v,1.45).map((x,i)=>x+(i?3:0)),color,10);
    }
  }
  function drawRacket(ctx,proj,r,ghost){
    const p=r.points, c=ghost?colors.ghost:racketColor(r);
    const thin=r.mode!=="stereo", dash=thin?[5,4]:[];
    const v=sub(p[4],p[3]),u=sub(p[6],p[3]);
    const face=(a,b)=>proj(along(along(p[3],u,a),v,b));
    const edge=Array.from({length:61},(_,i)=>face(Math.cos(i*Math.PI/30),Math.sin(i*Math.PI/30)));
    const unit=Math.max(.7,proj(p[3])[3]/200);
    path(ctx,[proj(p[0]),proj(p[2])],"#102c30",6*unit);
    path(ctx,[proj(p[0]),proj(p[2])],c,3*unit,dash);
    path(ctx,[proj(p[0]),proj(along(p[0],sub(p[4],p[0]),.24))],"#f1eee3",5*unit,dash);
    path(ctx,[face(-.68,-.733),proj(along(p[2],v,-.24)),face(.68,-.733)],c,1.8*unit,dash);
    for(let i=-5;i<=5;i++){
      const q=i/6,t=Math.sqrt(1-q*q);
      path(ctx,[face(q,-t),face(q,t)],c+"69",.7*unit);
      path(ctx,[face(-t,q),face(t,q)],c+"69",.7*unit);
    }
    path(ctx,edge,c,2.7*unit,dash);disk(ctx,face(0,0),2.8*unit,c,"#172f30");
  }
  function person(ctx,proj,frame,only,ghost=false){
    const joints={...frame.joints}, estimates=new Set(frame.estimated);
    if(only)for(const k of estimates)delete joints[k];
    const points=Object.fromEntries(Object.entries(joints).map(([k,v])=>[k,proj(v)]));
    const queue=[];
    const item=(z,draw)=>queue.push({z,draw});
    const bone=(a,b,color,radius,approx=false)=>{
      if(!a||!b)return;
      const weight=Math.max(1,radius*(a[3]+b[3])/2);
      const c=ghost?colors.ghost:approx?colors.estimate:color;
      item((a[2]+b[2])/2,()=>{
        if(approx){path(ctx,[a,b],c,weight*.66,[5,5]);return;}
        if(!ghost)path(ctx,[a,b],"#071a2488",weight+2);
        path(ctx,[a,b],c,weight);
        if(weight>3)path(ctx,[[a[0]-1,a[1]-1],[b[0]-1,b[1]-1]],"#ffffff55",weight*.35);
      });
    };
    const {left_shoulder:ls,right_shoulder:rs,left_hip:lh,right_hip:rh}=points;
    if(ls&&rs&&lh&&rh){
      const clavicle=mid(ls,rs),pelvis=mid(lh,rh);
      item((clavicle[2]+pelvis[2])/2-.04,()=>{
        ctx.beginPath();for(const p of [ls,rs,rh,lh])ctx.lineTo(p[0],p[1]);ctx.closePath();
        ctx.fillStyle=ghost?"#cabaff2b":"#bdded22a";ctx.fill();
      });
      bone(clavicle,pelvis,colors.core,.021);
    }
    const marker=frame.head_marker;
    const showHead=marker&&ls&&rs&&(!only||!marker.estimated);
    if(showHead){
      const head=proj(marker.center_m);
      bone(mid(ls,rs),head,colors.core,.026,marker.estimated);
      item(head[2]+.02,()=>{
        const r=.086*head[3];
        ctx.save();
        ctx.beginPath();ctx.ellipse(head[0],head[1],r,1.21*r,0,0,2*Math.PI);
        ctx.fillStyle=ghost?colors.ghost:marker.estimated?"#c7cabe66":"#aac4c5";ctx.fill();ctx.lineWidth=1.5;
        if(marker.estimated)ctx.setLineDash([4,3]);
        ctx.strokeStyle=marker.estimated?colors.estimate:"#f0ffff";ctx.stroke();ctx.restore();
      });
    }
    for(const [a,b] of links){
      const c=a.split("_")[0]===b.split("_")[0]?side(a):colors.core;
      bone(points[a],points[b],c,/ankle|knee/.test(b)?.042:.032,estimates.has(a)||estimates.has(b));
    }
    for(const [name,p] of Object.entries(points)){
      if((showHead&&name.includes("ear"))||name==="nose")continue;
      const r=Math.max(2.5,p[3]*(name.endsWith("wrist")?.023:.032));
      item(p[2]+.005,()=>{
        const c=ghost?colors.ghost:estimates.has(name)?colors.estimate:side(name);
        disk(ctx,p,r,"#102830",c,Math.max(1.5,r*.36));disk(ctx,p,r*.42,c);
      });
    }
    const r=frame.racket;
    if(r&&(!only||r.mode==="stereo")){
      const grip=proj(r.points[1]);
      // Schematic wrist-to-grip link. Neither a measured palm nor finger contact.
      if(points[r.wrist]&&r.grip_gap_m!==null&&!only){
        const wrist=points[r.wrist];
        item((wrist[2]+grip[2])/2+.01,()=>{
          const size=Math.max(3,grip[3]*.035);
          path(ctx,[wrist,grip],ghost?"#c5b6ff66":"#e6ece866",size);
          path(ctx,[wrist,grip],ghost?colors.ghost:"#f7f8ee",1.5,[2,3]);
          disk(ctx,grip,size*.7,null,ghost?colors.ghost:"#f3efdb",1.6);
        });
      }
      item(proj(r.points[3])[2],()=>drawRacket(ctx,proj,r,ghost));
    }
    ctx.save();if(ghost)ctx.globalAlpha=.46;
    queue.sort((a,b)=>a.z-b.z).forEach(q=>q.draw());ctx.restore();
  }
  function trail(ctx,proj,frames,index,only,prior=false){
    for(let j=index;j>Math.max(0,index-14);j--){
      const f=frames[j];
      const a=prior?frames[j-1].before:frames[j-1].racket,b=prior?f.before:f.racket;
      if(!(prior?b?.trail_link:(f.display_link??f.trail_link))||!a?.points||!b?.points)break;
      const paired=a.mode==="stereo"&&b.mode==="stereo";
      if(only&&!paired)break;
      if(frames[index].pts-frames[j-1].pts>.48)break;
      ctx.save();ctx.globalAlpha=.76*(1-(index-j)/14);
      const p=proj(b.points[3]),q=proj(a.points[3]);
      const c=prior?colors.ghost:racketColor(paired?b:(a.mode==="stereo"?b:a));
      path(ctx,[p,q],c,1.9,paired?[]:[4,4]);
      disk(ctx,q,2.4,c);ctx.restore();
    }
  }
  function body2d(ctx,points,convert,alpha=1){
    ctx.save();ctx.globalAlpha=alpha;
    for(const [a,b] of links)if(points[a]&&points[b])
      path(ctx,[convert(points[a]),convert(points[b])],side(a),2);
    for(const [name,p] of Object.entries(points))disk(ctx,convert(p),3,side(name),"#06212c");
    ctx.restore();
  }
  function flat(ctx,w,h,frame){
    for(const [i,key] of ["front","back"].entries()){
      const body=frame.body[key],pts=[...Object.values(body),...Object.values(frame.observations[key])];
      const x=w*(.25+.5*i);
      text(ctx,i?"镜面 · 2D":"正面 · 2D",x,40);
      if(!pts.length){text(ctx,"无合格观测",x,h/2);continue;}
      const bounds=[0,1].map(k=>[Math.min(...pts.map(p=>p[k])),Math.max(...pts.map(p=>p[k]))]);
      const c=bounds.map(([a,b])=>(a+b)/2),s=Math.min(w*.38/Math.max(1,bounds[0][1]-bounds[0][0]),h*.68/Math.max(1,bounds[1][1]-bounds[1][0]));
      const convert=p=>[x+(p[0]-c[0])*s,h*.54+(p[1]-c[1])*s];
      body2d(ctx,body,convert);
      for(const p of Object.values(frame.observations[key]))disk(ctx,convert(p),2.5,colors.paired);
    }
  }
  function rayGeometry(geometry,frame,name){
    if(!frame.joints[name]||frame.estimated.includes(name))return null;
    const [camera,virtual]=geometry.centers_m,n=geometry.mirror_normal,p=frame.joints[name];
    const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
    const v=sub(p,virtual),u=sub(p,camera);
    const t=(geometry.mirror_offset_m-dot(n,virtual))/dot(n,v);
    if(!(t>0&&t<1))return null;
    const bounce=along(virtual,v,t);
    const angle=Math.acos(Math.min(1,Math.abs(dot(u,v))/(Math.hypot(...u)*Math.hypot(...v))))*180/Math.PI;
    return {camera,virtual,bounce,p,angle};
  }
  function rays(canvas,geometry,frame,name,label){
    const {ctx,w,h}=context(canvas),r=rayGeometry(geometry,frame,name);
    if(!w||!h)return null;
    const cx=w/2,small=w<480;
    text(ctx,"Y–Z 侧视 · 同一曝光的两条光路",cx,small?37:46,colors.core,small?12:14);
    if(!r){
      text(ctx,"本帧没有"+label+"的双目定位",cx,h/2);
      text(ctx,"可在下方切换关节",cx,h/2+23,"#8aa8ad");return null;
    }
    const {camera,virtual,bounce,p,angle}=r;
    const margin=small?40:62,ground=h*.76;
    const scale=Math.min((w-2*margin)/(camera[1]-virtual[1]),(ground-85)/Math.max(-virtual[2],-camera[2]));
    const midY=(camera[1]+virtual[1])/2;
    const project=a=>[cx+(midY-a[1])*scale,ground+a[2]*scale];
    const [cam,vir,hit,pt]=[camera,virtual,bounce,p].map(project);
    const plane=z=>project([bounce[0],bounce[1]+(bounce[2]-z)*geometry.mirror_normal[2]/geometry.mirror_normal[1],z]);
    const top=plane(-3.75),base=plane(0);
    ctx.fillStyle="#8ddce908";ctx.fillRect(base[0],58,w-base[0],ground-58);
    path(ctx,[[14,ground],[w-14,ground]],"#93c4b75e",1.4);
    path(ctx,[top,base],"#9cb9bf",3);
    text(ctx,"镜面",base[0],ground+24,colors.core,12);
    path(ctx,[cam,pt],colors.paired,2.4);
    path(ctx,[cam,hit,pt],colors.left,2.4);
    path(ctx,[hit,vir],colors.left+"aa",1.7,[5,6]);
    disk(ctx,cam,7,"#ecf4ea","#254442",2);
    disk(ctx,vir,7,null,colors.left,2);
    disk(ctx,pt,6,colors.paired,"#163934",2);disk(ctx,hit,4,colors.left,"#19353d",1.5);
    text(ctx,"实体相机",cam[0],cam[1]-16,colors.core);
    text(ctx,"虚拟机位",vir[0],vir[1]-16,colors.left);
    text(ctx,label,pt[0]-11,pt[1]+15,colors.paired,12,"right");
    text(ctx,"反射点",hit[0]+12,hit[1]+15,colors.left,12,"left");
    text(ctx,"虚线为反射光路的延长线",cx,h-16,"#abc2c3",11);
    return angle;
  }
  function draw(canvas,report,index,view,other){
    const {ctx,w,h}=context(canvas),frame=report.frames[index];
    if(!w||!h)return;
    if(report.meta.geometry.reason){flat(ctx,w,h,frame);return;}
    const split=other&&view.split;
    const drawOne=(f,width,label)=>{
      const proj=projector(view.center,view,width,h);
      court(ctx,proj,view.center,report.meta.geometry,width,h);
      if(!split&&other)person(ctx,proj,other,view.only,true);
      if(f===frame&&view.prior&&!other){
        if(view.trail)trail(ctx,proj,report.frames,index,view.only,true);
        const old=f.before;
        if(old?.points&&(!view.only||old.mode==="stereo")){
          ctx.save();ctx.globalAlpha=.75;drawRacket(ctx,proj,old,true);ctx.restore();
        }
        const status=old?.mode==="stereo"?"双目":old?.mode==="anchored"?(view.only?"已隐藏估计":"约束估计"):"缺失";
        text(ctx,"旧版 · "+status,width/2,h-17,colors.ghost);
      }
      if(f===frame&&view.trail)trail(ctx,proj,report.frames,index,view.only);
      if(f===frame&&view.initialPath?.length>1){
        path(ctx,view.initialPath.map(p=>proj(p)),"#fff1b9",2,[4,4]);
      }
      if(f===frame&&view.wristPath?.length>1){
        const color=side(report.meta.hand+"_wrist");
        ctx.save();
        for(let j=1;j<view.wristPath.length;j++){
          ctx.globalAlpha=.85*(1-(j-1)/14);
          const p=proj(view.wristPath[j]);
          path(ctx,[proj(view.wristPath[j-1]),p],color,1.8);
          disk(ctx,p,2.1,color);
        }
        ctx.restore();
      }
      if(Object.keys(f.joints).length)person(ctx,proj,f,view.only);
      else text(ctx,"本帧三维证据不足",width/2,h/2);
      if(label)text(ctx,label,width/2,h-17);
    };
    if(!split){drawOne(frame,w);return;}
    for(const [i,f] of [frame,other].entries()){
      ctx.save();ctx.translate(i*w/2,0);ctx.beginPath();ctx.rect(0,0,w/2,h);ctx.clip();
      drawOne(f,w/2,(i?"对照":"当前")+" · F"+f.frame_id);ctx.restore();
    }
    path(ctx,[[w/2,0],[w/2,h]],"#839eaa60");
  }
  return {colors,links,presets,center,projector,draw,context,path,disk,text,side,body2d,rayGeometry,rays};
})();
if(typeof module!=="undefined")module.exports=MotionScene;
