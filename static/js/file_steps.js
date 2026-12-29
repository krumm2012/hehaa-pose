"use strict";
// Keep incompatible world frames separate even in the automatic display.
const FileSteps = (() => {
  const titles = {metric:"击球窗口 · 有尺度",relative:"单目 · 髋部相对",
    window:"击球窗口 · 相对姿态",session:"会话整段拟合",stereo:"会话双目对照",missing:"本帧暂无骨架"};
  const hasBody = layer => Boolean(layer && Object.keys(layer.joints).length);
  function choose(f, requested) {
    if(requested!=="smart")return requested;
    if(f.window?.mode==="metric")return "window";
    if(hasBody(f.session))return "session";
    if(f.window)return "window";
    return "relative";
  }
  function sample(f, requested) {
    const key=choose(f,requested), layer=f[key], isSession=key==="stereo"||key==="session";
    const kind=!layer?"missing":layer.mode==="metric"?"metric":key;
    const joints=layer?.joints||{}, estimated=layer?.inferred||[], event=layer?.event;
    const group=key==="window"?kind+":"+event:kind;
    const body=isSession&&f.session_observations?f.session_observations:{front:f.body.front,back:{}};
    const frame={...f,joints,estimated,group,kind,event,body,racket:layer?.racket||null,
      observations:{front:{},back:{}},reprojected:layer?.projection||{},continuous:!!layer?.continuous&&f.continuous};
    // The reference model has twelve joints. Do not add a measured head.
    if(joints.left_shoulder&&joints.right_shoulder&&joints.left_hip&&joints.right_hip){
      const c=joints.left_shoulder.map((x,i)=>(x+joints.right_shoulder[i])/2);
      const mid=joints.left_hip.map((x,i)=>(x+joints.right_hip[i])/2);
      frame.head_marker={estimated:true,center_m:c.map((x,i)=>x+.39*(x-mid[i]))};
    }
    return frame;
  }
  function linked(a,b,step) {
    return !!(a&&b&&b.continuous&&a.group===b.group&&b.frame_id===a.frame_id+step&&
      Number.isFinite(a.pts)&&Number.isFinite(b.pts)&&b.pts>a.pts&&!b.cut);
  }
  function wrist(frames,i,side,step) {
    const p=[], k=side+"_wrist";
    if(!Number.isFinite(frames[i].pts))return p;
    for(let j=i;j>=Math.max(i-14,0);j--){
      if(!frames[j].joints[k]||(j<i&&!linked(frames[j],frames[j+1],step))||
         frames[i].pts-frames[j].pts>.48)break;
      p.push(frames[j].joints[k]);
    }
    return p;
  }
  function arm(f, side) {
    return ["shoulder","elbow","wrist"].every(n=>f.joints[side+"_"+n]);
  }
  function frameAddress(fid, step, pageSize, total) {
    if(!Number.isInteger(fid)||fid<0||fid%step||fid/step>=total)throw Error("请输入采样范围内的原片帧号");
    return {page:Math.floor(fid/step/pageSize),index:fid/step%pageSize};
  }
  function viewer({request, onError, onPosition}) {
    const $=id=>document.getElementById(id), S=MotionScene;
    let result, raw, frames=[], index=0, readImage=null, ticket=0, timer=null, expected=0;
    let target=0, active=false, loading=false, centers=new Map(), drag;
    const camera={zoom:1,angles:S.presets.oblique.slice(),only:false};
    function pause(){
      if(timer!==null)clearTimeout(timer);
      timer=null;$("play").textContent="播放";
    }
    function setActive(value) {
      active=value;
      if(!active)pause();
      else if(raw)draw();
    }
    function reset(next) {
      pause();ticket++;result=next;raw=null;frames=[];readImage=null;index=0;target=0;
      loading=false;centers.clear();
      $("viewer").hidden=true;$("loading").hidden=true;$("retry").hidden=true;
      $("layer").value="smart";$("side").value=result.hand==="left"?"left":"right";
      $("shots").replaceChildren();
      for(const e of result.summary.events){
        const button=document.createElement("button");
        button.type="button"; button.dataset.fid=e.frame;
        button.textContent="F"+e.frame+" · "+e.label;
        const tag=document.createElement("span");
        tag.textContent=e.mode==="metric"?"　有尺度":e.mode==="relative"?"　相对":"　待核查";
        button.append(tag);
        button.title=e.reason||("左臂 "+e.left+"/"+e.samples+" · 右臂 "+e.right+"/"+e.samples);
        button.onclick=()=>go(e.frame);$("shots").append(button);
      }
    }
    function rebuild(){
      if(!raw)return;
      const mode=$("layer").value;
      frames=raw.frames.map(f=>sample(f,mode));
      centers.clear();
      // A camera cut also resets the orbit centre and trail.
      let scene=0;
      const groups=new Map();
      frames.forEach((f,i)=>{
        if(f.cut)scene++;
        f.group=scene+"/"+f.group;
        if(!groups.has(f.group))groups.set(f.group,[]);
        groups.get(f.group).push(f);
        f.trail_link=linked(frames[i-1],f,raw.meta.step);
      });
      for(const [k,group] of groups)centers.set(k,S.center(group));
      draw();
    }
    async function go(fid){
      pause();
      const s=result.summary, size=raw?.meta.page_size||360;
      let turn=ticket;
      try{
        const addr=frameAddress(fid,s.step,size,Math.ceil(s.frames/s.step));
        onError("");
        target=fid;
        if(raw?.meta.page===addr.page&&!loading){$("retry").hidden=true;setIndex(addr.index);return;}
        if(loading)return;
        loading=true;
        turn=++ticket;
        const key=result.key;
        $("retry").hidden=true;$("viewer").hidden=true;$("loading").hidden=false;
        $("loading").lastChild.textContent=" 正在按源帧解码原片，核对姿态与时间…";
        const data=await request({action:"page",key,page:addr.page});
        if(turn!==ticket)return;
        if(data.schema!=="tennis.file-motion-frames.v1"||data.meta.key!==key||!data.frames?.length||
           data.frames.length!==data.images?.length||data.meta.page!==addr.page||
           data.frames[addr.index]?.frame_id!==fid)throw Error("原片帧或分析版本与请求不一致");
        raw=data;loading=false;
        const m=raw.meta;
        for(const option of $("layer").options){
          if(["stereo","session"].includes(option.value))option.disabled=!data.frames.some(f=>hasBody(f[option.value]));
          if(option.disabled&&option.selected)$("layer").value="smart";
        }
        if(m.session?.hand&&result.hand==="auto")$("side").value=m.session.hand;
        readImage=MotionSource.loader(raw,()=>{if(raw===data&&active)drawImage();});
        $("scrub").max=raw.frames.length-1;
        $("jump").max=(m.total-1)*m.step;$("jump").step=m.step;
        $("pages").hidden=m.total<=m.page_size;
        $("page").textContent=(m.page+1)+" / "+Math.ceil(m.total/m.page_size);
        $("earlier").disabled=m.page===0;$("later").disabled=m.offset+raw.frames.length>=m.total;
        $("viewer").hidden=false;$("loading").hidden=true;
        const pending=target;
        index=addr.index;rebuild();setIndex(index);
        if(pending!==fid)go(pending);
      }catch(e){
        if(!result||turn!==ticket)return;
        loading=false;$("loading").hidden=true;$("retry").hidden=false;
        if(frames.length){$("viewer").hidden=false;$("jump").value=frames[index].frame_id;}
        onError(e.message);
      }
    }
    function setIndex(i){
      if(!frames.length)return;
      index=Math.max(0,Math.min(i,frames.length-1));
      const f=frames[index];target=f.frame_id;
      $("scrub").value=index;$("jump").value=f.frame_id;
      $("prev").disabled=f.frame_id===0;
      $("next").disabled=f.frame_id/raw.meta.step>=raw.meta.total-1;
      $("frame-label").textContent="F"+f.frame_id;
      $("time").textContent=(Number.isFinite(f.pts)?"":"约 ")+f.seconds.toFixed(3)+" s";
      if(active){onPosition(f.frame_id);draw();}
    }
    function drawImage(){
      if(!active||!readImage||!frames.length)return;
      MotionSource.draw($("image"),{frames,meta:{preview:raw.meta.preview,racket_points:[]}},
        index,readImage(index,"both"),"both",$("overlay").value,false,null);
    }
    function detail(f,side){
      const meta=raw.meta, session=meta.session;
      const window=f.window;
      const event=result.summary.events.find(e=>e.frame===window?.event||e.frame===f.frame_id);
      const relative=["relative","window"].includes(f.kind);
      const sessionLayer=["session","stereo"].includes(f.kind);
      const group=frames.filter(row=>row.group===f.group);
      const left=group.filter(v=>arm(v,"left")).length,right=group.filter(v=>arm(v,"right")).length;
      $("mode").textContent=titles[f.kind]+(f.event!=null?" · F"+f.event:"");
      $("arm-status").textContent=(arm(f,"left")?"左臂齐全":"左臂不全")+" · "+(arm(f,"right")?"右臂齐全":"右臂不全");
      const overlay=$("overlay").value;
      const projected=Object.keys(f.reprojected.front||{}).length>0;
      $("image-note").textContent=overlay==="clean"?"原画":(overlay==="observed"?"二维观测":
        overlay==="projected"?(projected?"三维回投":"无可信回投"):
          projected?"实心为二维观测，空心为三维回投":"仅显示二维观测，无可信回投")+
          (sessionLayer?" · 冻结机位":" · RTMPose-X");
      $("coverage").textContent="本页同一视图 · 左臂 "+left+"/"+group.length+" · 右臂 "+right+"/"+group.length;
      const remarks=[];
      if(relative)remarks.push("髋部为相对原点，仅供动作对照，不可读作场地距离或真实速度。");
      if(f.kind==="metric")remarks.push((window.temporal?"整窗优化":"击球邻域拟合")+"，本拍约束 "+window.grip+" 个腕点。"+
        (window.floor_calibrated?"":"地面高度仅供示意。")+(f.racket?(f.racket.mirror?"本帧有镜面拍框。":"本帧拍框由刚体约束推算。"):"本帧未给出球拍。"));
      if(f.kind==="session")remarks.push("原片先验与本场镜面联合拟合，本帧 "+f.estimated.length+" 个关节由单视角补估。");
      if(f.kind==="stereo")remarks.push("仅显示本场双目支持且通过复核的关节，不含单视角补点。");
      if(session?.reason)remarks.push(session.reason+"。");
      if(f.kind==="missing")remarks.push("此处没有所选来源的合格骨架，可切回自动选择。");
      $("evidence").textContent=remarks.join(" ");
      const alerts=f.flags.map(flag=>flag.side+"臂"+flag.reason+(flag.drop2d?"，已隐藏二维腕肘":"，已弃用单目深度"));
      if(event?.reason)alerts.push(event.reason);
      if(f.interval_reason&&!["no_previous_frame"].includes(f.interval_reason))alerts.push(
        !meta.pts?"时间为帧率估算，腕迹已停用":f.cut?"镜头切换":"与前帧源时间不连续");
      if(window?.continuous===false&&window?.event&&f.frame_id!==event?.first&&f.continuous)alerts.push("原版窗口未连接此时间间隔");
      const label=side==="left"?"左腕":"右腕";
      $("status").textContent=label+(f.joints[side+"_wrist"]?"可见":"缺少合格位置")+
        (event?" · "+event.label+(event.verified?"（已确认）":"（候选）"):"");
      $("caution").textContent=alerts.join("。")||"姿态和头部轮廓仅供复核，不计入实时评分。";
      for(const b of $("shots").children)b.setAttribute("aria-pressed",String(Number(b.dataset.fid)===(event?.frame??f.frame_id)));
    }
    function drawScene(){
      if(!active||!frames.length)return;
      const f=frames[index], side=$("side").value;
      camera.center=centers.get(f.group);
      camera.trail=$("trail").checked;
      camera.wristPath=camera.trail?wrist(frames,index,side,raw.meta.step):[];
      S.draw($("scene"),{frames,meta:{hand:side,geometry:{}}},index,camera,null);
    }
    function draw(){
      if(!active||!frames.length)return;
      drawImage();drawScene();detail(frames[index],$("side").value);
    }
    function step(n){
      if(!raw||loading)return;
      const fid=frames[index].frame_id+n*raw.meta.step;
      if(fid>=0&&fid/raw.meta.step<raw.meta.total)go(fid);
    }
    function tick(){
      if(!active||index>=frames.length-1){pause();return;}
      const a=frames[index],b=frames[index+1],m=raw.meta;
      const dt=Number.isFinite(a.pts)&&Number.isFinite(b.pts)?b.pts-a.pts:m.step/m.fps;
      expected+=1000*dt/Number($("rate").value);
      timer=setTimeout(()=>{setIndex(index+1);tick();},Math.max(0,expected-performance.now()));
    }
    function play(){
      if(timer!==null){pause();return;}
      if(index===frames.length-1)setIndex(0);
      expected=performance.now();$("play").textContent="暂停";tick();
    }
    $("prev").onclick=()=>step(-1);$("next").onclick=()=>step(1);$("play").onclick=play;
    $("earlier").onclick=()=>go((raw.meta.offset-raw.meta.page_size)*raw.meta.step);
    $("later").onclick=()=>go((raw.meta.offset+raw.meta.page_size)*raw.meta.step);
    $("retry").onclick=()=>go(target);
    $("download-page").onclick=()=>{
      if(!raw||loading)return;
      const {images,...data}=raw;
      const blob=new Blob([JSON.stringify(data)],{type:"application/json"});
      const a=document.createElement("a");
      a.href=URL.createObjectURL(blob);
      a.download="3d-"+raw.meta.key.slice(0,10)+"-F"+frames[0].frame_id+"-F"+frames[frames.length-1].frame_id+".json";
      a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),10000);
    };
    $("scrub").oninput=()=>{pause();setIndex(Number($("scrub").value));};
    $("jump").onchange=()=>go($("jump").valueAsNumber);
    $("layer").onchange=()=>{pause();rebuild();};
    for(const id of ["side","trail","overlay"])$(id).onchange=draw;
    $("angle").onchange=()=>{camera.angles=S.presets[$("angle").value].slice();drawScene();};
    $("reset").onclick=()=>{$("angle").value="oblique";camera.zoom=1;$("angle").onchange();};
    const scene=$("scene");
    scene.onpointerdown=e=>{
      scene.setPointerCapture(e.pointerId);
      drag={x:e.clientX,y:e.clientY,angles:camera.angles.slice(),id:e.pointerId};
    };
    scene.onpointermove=e=>{
      if(e.pointerId!==drag?.id)return;
      camera.angles=[drag.angles[0]+(e.clientX-drag.x)*.009,
        Math.max(-1.57,Math.min(1.57,drag.angles[1]+(e.clientY-drag.y)*.008))];
      $("angle").value="custom";drawScene();
    };
    scene.onlostpointercapture=()=>{drag=null;};
    scene.addEventListener("wheel",e=>{
      e.preventDefault();camera.zoom=Math.max(.45,Math.min(3,camera.zoom*Math.exp(-e.deltaY*.001)));drawScene();
    },{passive:false});
    document.addEventListener("keydown",e=>{
      if(!active||loading||!frames.length||e.altKey||e.ctrlKey||e.metaKey||
         /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName))return;
      if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();step(e.key==="ArrowRight"?1:-1);}
      if(e.key===" "&&e.target.tagName!=="BUTTON"){e.preventDefault();play();}
    });
    document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
    new ResizeObserver(draw).observe(scene);
    return {reset,go,setActive,position:()=>frames[index]?.frame_id};
  }
  return {viewer,choose,sample,linked,wrist,frameAddress,arm};
})();
if(typeof module!=="undefined")module.exports=FileSteps;
