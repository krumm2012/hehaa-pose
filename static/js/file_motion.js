"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const url=new URL(location.href), sid=url.searchParams.get("session_id"), vid=url.searchParams.get("video_id");
  if(!sid&&!vid){
    const input=$("video-file"), choose=$("choose-video"), retry=$("retry-upload");
    const note=$("upload-status");
    $("source").textContent="本地视频 · 离线分析";
    $("picker").hidden=false;
    choose.onclick=()=>input.click();
    input.onchange=async()=>{
      const file=input.files[0];
      if(!file||choose.disabled)return;
      choose.disabled=true;
      const id=await uploadVideoFile(file,{note,retry});
      if(id){
        note.textContent=file.name+" · 正在打开三维分析…";
        location.replace("/static/file_motion.html?video_id="+encodeURIComponent(id));
      }else choose.disabled=false;
    };
    retry.onclick=()=>input.onchange();
    return;
  }
  $("change-video").hidden=false;
  const binding=sid?{session_id:sid}:{video_id:vid};
  const hands={right:"右手",left:"左手",auto:"自动"};
  const labels={metric:"有尺度",relative:"髋部相对",none:"缺少骨架"};
  let token=null, source=null, info, result, job=null, busy=false, tab="", polling, generation=0;
  function error(message=""){
    $("error").textContent=message;$("error").hidden=!message;
  }
  async function request(payload){
    for(let i=0;i<2;i++){
      if(!token){
        const config=await fetch("/api/config",{cache:"no-store"});
        if(!config.ok)throw Error("请确认本地工作台已启动");
        token=(await config.json()).token;
      }
      const response=await fetch("/api/motion-3d/file",{method:"POST",cache:"no-store",
        headers:{"Content-Type":"application/json","X-Control-Token":token},
        body:JSON.stringify({...binding,source,...payload})});
      if(i===0&&response.status===403){token=null;continue;}
      const data=await response.json();
      if(!response.ok)throw Error(data.message||data.error||"无法加载分析");
      return data;
    }
    throw Error("请刷新工作台后重试");
  }
  function route(view,fid){
    if(result)url.searchParams.set("result",result.key);
    url.hash=view==="frames"?"frame="+fid:view;
    history.replaceState(null,"",url);
  }
  const player=FileSteps.viewer({request,onError:error,onPosition:fid=>route("frames",fid)});
  function show(view,fid){
    if(!result)return;
    error();tab=view;
    for(const button of document.querySelectorAll("[data-view]")){
      const match=button.dataset.view===view;
      button.setAttribute("aria-pressed",String(match));$(button.dataset.view).hidden=!match;
    }
    player.setActive(view==="frames");
    // Stop native animation and free its WebGL contexts while looking at source frames.
    if(view!=="motion")$("report").removeAttribute("src");
    else if($("report").getAttribute("src")!==$("native").href)$("report").src=$("native").href;
    if(view==="frames"){
      const target=fid??player.position()??result.summary.events[0]?.frame??0;
      route(view,target);player.go(target);
    }else route(view);
  }
  function revisionText(r){
    const d=new Date(r.created_at*1000);
    const reviewed=r.summary.events.filter(v=>v.verified).length;
    return d.toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false})+
      " · "+(r.reviewed?"复核 "+reviewed+" 拍":"自动分析")+" · "+hands[r.hand];
  }
  function params(){
    $("review-params").textContent="重算将使用上方分析设置 · "+hands[$("hand").value]+" · "+
      $("racket").value+" 英寸球拍 · "+$("ball").value+" mm 球径。原版本保留。";
  }
  function addReview(event={}){
    const row=document.createElement("div");row.className="rev";
    row.innerHTML='<label>原片帧号<input name="fid" required type="number" min="0"></label>'+
      '<label>动作<input required name="label" list="strokes" maxlength="60"></label>'+
      '<label class="note">复核备注<input name="note" maxlength="1000"></label>'+
      '<label class="check"><input name="verified" type="checkbox">已确认</label>'+
      '<button type="button" class="watch">看原帧</button><button type="button" class="remove">移除</button>'+
      '<div class="explain"></div>';
    const [frame,label,note,verified]=row.querySelectorAll("input");
    const s=result.summary;
    frame.step=s.step;frame.max=s.frames-1;
    frame.value=event.frame??player.position()??"";label.value=event.label??"挥拍";
    note.value=event.note??"";verified.checked=event.verified===true;
    // Edited identity or stroke type always requires a fresh explicit confirmation.
    for(const input of [frame,label])input.oninput=()=>{verified.checked=false;row.querySelector(".explain").textContent="动作或帧号已更改，请重新核对原片。";};
    row.querySelector(".watch").onclick=()=>{if(frame.reportValidity())show("frames",frame.valueAsNumber);};
    row.querySelector(".remove").onclick=()=>row.remove();
    row.querySelector(".explain").textContent=event.mode?
      [labels[event.mode],event.samples?"左臂 "+event.left+"/"+event.samples+" · 右臂 "+event.right+"/"+event.samples:null,
       event.grip?event.grip+" 腕约束":null,event.reason].filter(Boolean).join(" · "):"新加参考帧，尚未求解";
    $("review-rows").append(row);
  }
  function resetReview(){
    $("review-rows").replaceChildren();
    for(const e of result.summary.events)addReview(e);
    if(!result.summary.events.length)addReview();
    params();
  }
  function summary(s){
    const values=[[s.frames,"原片帧"],[s.events.length,"个参考动作"],[s.replay.metric,"拍有尺度"],
      [s.replay.relative,"拍相对姿态"],[s.events.filter(e=>e.grip===2).length,"拍双腕约束"],
      [s.arm_flags,"条手臂保护记录"],[result.elapsed_seconds.toFixed(1),"秒计算"]];
    if(s.replay.none)values.splice(4,0,[s.replay.none,"拍无骨架"]);
    $("summary").replaceChildren();
    for(const [value,label] of values){
      const span=document.createElement("span"), b=document.createElement("b");
      b.textContent=value;span.append(b,label);$("summary").append(span);
    }
    const messages=[];
    if(!s.events.length)messages.push("没有可靠的挥拍候选。可逐帧查看原片，再在复核表中添加参考帧。");
    else if(!s.replay.metric)messages.push("此版本没有通过带尺度的击球拟合。可在逐帧对照中查看相对姿态或已标定场次的整段骨架。");
    if(!s.pts)messages.push("原片时间不可用。时间按帧率估算，不能用作真实速度。");
    if(s.depth_check_error)messages.push("辅助深度复核未完成。");
    $("notice").hidden=!messages.length;$("notice").textContent=messages.join(" ");
  }
  function select(key,view="motion",fid){
    result=info.results.find(r=>r.key===key)||info.results[0];
    if(!result){$("setup").hidden=false;return;}
    $("settings").hidden=false;$("setup").hidden=true;$("results").hidden=false;
    $("versions").hidden=false;$("version").value=result.key;
    $("hand").value=result.hand;$("racket").value=result.racket_inch;$("ball").value=result.ball_mm;
    const s=result.summary;
    summary(s);
    $("native").href=result.base+"index.html"+(s.replay.metric+s.replay.relative?"#motion":"");
    $("provenance").textContent="本机离线 · 引擎 "+info.solver.slice(0,8)+
      (result.reused_observations?" · 已复用原片姿态":"")+" · 每 "+s.step+
      " 帧采样 · 原版动力链按平均采样间隔计算 · 仅供复核";
    for(const [id,name] of Object.entries({"download-review":"复核表.json","download-joints":"逐帧观测.csv",
      "download-3d":"三维动力链.csv","download-json":"分析.json"}))$(id).href=result.base+encodeURIComponent(name);
    player.reset(result);resetReview();show(view,fid);
  }
  function setBusy(value){
    busy=value;
    $("progress").hidden=!value;
    for(const id of ["hand","racket","ball","start","recompute","version"])$(id).disabled=value;
    $("cancel").disabled=!job;
    if(info&&!info.installed)$("start").disabled=$("recompute").disabled=true;
  }
  function updateVersions(){
    $("version").replaceChildren(...info.results.map(r=>new Option(revisionText(r),r.key)));
  }
  function finished(data){
    clearTimeout(polling);job=null;setBusy(false);
    if(data.state==="done"){
      const r=data.result;
      info.results=[r,...info.results.filter(item=>item.key!==r.key)];
      updateVersions();select(r.key);
    }else error(data.stage||"任务未完成");
  }
  function track(data){
    if(data.state!=="running"){finished(data);return;}
    job=data;setBusy(true);
    $("stage").textContent=data.stage;
    $("elapsed").textContent=Math.max(0,Math.round(Date.now()/1000-data.started_at))+" 秒";
    const turn=++generation;
    clearTimeout(polling);
    polling=setTimeout(async()=>{
      try{
        const next=await request({action:"status",job_id:data.job_id});
        if(turn===generation)track(next);
      }catch(e){
        if(turn!==generation)return;
        job=null;setBusy(false);error(e.message+"。刷新可重新连接进行中的任务。");
      }
    },1150);
  }
  async function start(review){
    if(busy||!source)return;
    if(!$("options").checkValidity()){$("setup").hidden=false;$("options").reportValidity();return;}
    error();setBusy(true);$("stage").textContent="核对分析设置";$("elapsed").textContent="";
    try{
      const data=await request({action:"start",hand:$("hand").value,
        racket_inch:$("racket").valueAsNumber,ball_mm:$("ball").valueAsNumber,review});
      track(data);
    }catch(e){job=null;setBusy(false);error(e.message);}
  }
  $("options").onsubmit=e=>{e.preventDefault();start(null);};
  $("options").oninput=params;
  $("review-form").onsubmit=e=>{
    e.preventDefault();
    const events=Array.from($("review-rows").children,row=>{
      const [frame,label,note,verified]=row.querySelectorAll("input");
      return {frame:frame.valueAsNumber,label:label.value.trim(),note:note.value,verified:verified.checked};
    });
    if(!events.length){error("请至少保留一个待复核动作。");return;}
    if(new Set(events.map(item=>item.frame)).size!==events.length){error("原片帧号重复，请核对复核表。");return;}
    start({source,events});
  };
  $("settings").onclick=()=>{$("setup").hidden=!$("setup").hidden;};
  $("cancel").onclick=async()=>{
    if(!job)return;
    $("cancel").disabled=true;
    try{await request({action:"cancel",job_id:job.job_id});}
    catch(e){error(e.message);}
  };
  $("version").onchange=()=>select($("version").value,tab,tab==="frames"?player.position():undefined);
  $("add").onclick=()=>addReview();$("restore").onclick=resetReview;
  for(const b of document.querySelectorAll("[data-view]"))b.onclick=()=>show(b.dataset.view);
  async function open(){
    if(sid&&vid)throw Error("请只选择一段本地视频或一场训练复盘。");
    if(sid){$("home").textContent="← 训练复盘";$("home").href="/astra?session_id="+encodeURIComponent(sid);}
    else $("home").href="/?video_id="+encodeURIComponent(vid);
    info=await request({action:"open"});source=info.source;
    $("source").textContent=(sid?"本地场次":"本地原片")+" · "+(info.size/1048576).toFixed(1)+" MiB · "+source.slice(0,10);
    updateVersions();setBusy(false);
    const hash=url.hash.slice(1), frame=/^frame=(\d+)$/.exec(hash);
    select(url.searchParams.get("result"),frame?"frames":hash==="review"?"review":"motion",frame?Number(frame[1]):undefined);
    if(info.job)track(info.job);
    else if(!info.installed)error("本机尚未安装全窗引擎。请在项目目录运行 ./venv_yolo26/bin/python -m reconstruction.file_engine");
    else if(info.invalid)error(info.invalid+" 个版本未通过摘要核对，已隐藏。");
  }
  open().catch(e=>{$("source").textContent="未能打开原片";error(e.message);});
})();
