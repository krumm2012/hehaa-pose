"use strict";
(()=>{
  const $=id=>document.getElementById(id);
  const T=MotionTimeline,S=MotionScene;
  const sid=new URLSearchParams(location.search).get("session_id");
  const embedded=$("bundle");
  const strokes={"Forehand":"正手","Backhand":"反手","Two-Handed Backhand":"双反","One-Handed Backhand":"单反","Serve":"发球","Volley":"截击"};
  const reasons={
    no_snapshot:"这场录像没有冻结的七点标定",
    insufficient_pairs:"肩、髋和膝的有效双视角对应点不足",
    geometry_conflict:"镜面观测与本场标定不一致",
    geometry:"本帧身体对应点未通过几何检查",no_observation:"本帧没有通过核对的球拍观测",
    hand_conflict:"两侧握拍手无法核对",view_conflict:"双视角球拍不一致",
    no_wrist_depth:"握拍手腕缺少双目深度",insufficient_shape:"拍框或拍头观测不足",
    fit_rejected:"拍形、握拍距离或回投误差未通过检查",
    arm_overlap:"候选球拍与手臂重合，无法可靠辨认",
    single_unconfirmed:"单视角补检缺少其他裁剪或相邻帧佐证"
  };
  let report,frames,meta,view,index,lo,hi,selected,readImage,layer,playing=false,timer,loadedPage=0;
  const num=(x,unit="",digits=1)=>Number.isFinite(x)?x.toFixed(digits)+unit:"—";
  const px=x=>num(x," px");
  const cm=x=>Number.isFinite(x)?num(100*x," cm"):"—";
  const models={n:"YOLO26-N",m:"YOLO26-M",x:"RTMPose-X"};
  const baseline=()=>meta.pose_review?.arm_review&&!meta.pose_review.reason?"cascade":"before";
  function armIssue(f){
    const key=meta.hand+"_wrist",reason=f.joint_rejections[key];
    if(reason==="missing_pair"){
      const views=["front","back"].filter(v=>!f.body[v][key]).map(v=>v==="front"?"正面":"镜面");
      return views.join("和")+"缺少合格腕点";
    }
    return {bone_outlier:"前臂长度异常",missing_parent:"肩或肘未通过检查",reprojection:"腕点回投超限",
      outside_mirror:"腕点在镜区外",arm_jump:"肘腕同步跳变"}[reason]||
      (f.pose_review.after.torso<3?"肩髋双目点不足":"持拍臂双目证据不足");
  }
  const poseIssues={no_original:"合成录像不能用于姿态重测",unsupported_mirror:"镜面裁剪或遮罩不支持重测",
    unknown_recording:"未识别原始模型或惯用手",model_missing:"未安装权重",digest_mismatch:"权重校验失败",
    runtime_missing:"未安装 ONNX Runtime",coreml_unavailable:"Core ML 不可用",
    invalid_output:"模型输出异常",load_failed:"加载失败",inference_failed:"推理中断"};
  const label=e=>"第 "+e.event_id+" 拍";
  function node(tag,value,parent){
    const n=document.createElement(tag);n.textContent=value;parent.append(n);return n;
  }
  function press(parent,key,value){
    $(parent).querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset[key]===value)));
  }
  function activeEvent(){
    return selected||meta.events.find(e=>T.contains(e,frames[index]));
  }
  function compareEvent(){
    const val=$("compare").value;
    return val===""?null:meta.events[Number(val)];
  }
  function reference(){
    const e=compareEvent(),current=activeEvent();
    $("layout").hidden=!e;
    $("compareStatus").classList.toggle("split",view.split);
    if(!e){$("compareStatus").textContent="";return null;}
    const matched=T.match(frames,index,current,e);
    let status="超出可对齐的源时间范围";
    if(!current)status="请选择当前拍次";
    if(e===current)status="请选择其他拍次";
    if(matched){
      const f=frames[matched.index];
      status=(view.split?"":"紫色 · ")+label(e)+"  F"+f.frame_id+" · 偏差 "+num(matched.drift*1000," ms",0);
    }
    $("compareStatus").textContent=status;
    return matched?frames[matched.index]:null;
  }
  function world(){
    if(!report)return;
    if(view.rays){
      const landmark=$("landmark");
      const a=S.rays($("world"),meta.geometry,frames[index],landmark.value,landmark.selectedOptions[0].text);
      $("angle").textContent="交会锐角 "+num(a,"°");
      return;
    }
    view.wristPath=$("wristTrail").checked&&meta.pose_review?T.wristTrail(frames,index,lo,meta.hand):null;
    view.initialPath=$("initialTrail").checked?T.wristTrail(frames,index,lo,meta.hand,true):null;
    S.draw($("world"),report,index,view,reference());
  }
  function source(){
    if(!report)return;
    const mode=$("crop").value;
    MotionSource.draw($("image"),report,index,readImage(index,mode),mode,layer,view.only,
                      view.rays?$("landmark").value:null);
  }
  function strip(){
    const {ctx,w,h}=S.context($("strip"));
    const x=i=>hi===lo?w/2:w*(i-lo)/(hi-lo);
    const step=w/Math.max(1,hi-lo);
    const compare=!$("trackLabels").hidden;
    const color=mode=>mode==="stereo"?"#179775":mode==="anchored"?"#e9b359":"#d8e1df";
    for(let i=lo;i<=hi;i++){
      const f=frames[i];
      if(compare){
        ctx.fillStyle=color(f.before.mode);
        ctx.fillRect(x(i)-step/2,8,step+.6,8);
      }
      ctx.fillStyle=color(f.racket?.mode);
      ctx.fillRect(x(i)-step/2,compare?19:14,step+.6,compare?9:11);
      if(f.display_break==="angle"){ctx.fillStyle="#b5473b";ctx.fillRect(x(i)-1.5,18,3,11);}
    }
    for(const e of meta.events){
      const pos=T.extent(frames,e);
      if(!pos||pos[0]>hi||pos[1]<lo)continue;
      const c=T.contact(frames,e);
      S.path(ctx,[[x(pos[0]),h-4],[x(pos[1]),h-4]],"#8aaba2",2.5);
      if(c>=lo&&c<=hi){
        S.path(ctx,[[x(c),8],[x(c),h-4]],"#27655f",1.5);
        S.disk(ctx,[x(c),8],3.3,"#27655f");
      }
    }
  }
  function metrics(){
    const f=frames[index], r=f.racket, paired=Object.keys(f.joints).length-f.estimated.length;
    const values=Object.values(f.residuals_px).flatMap(Object.values).sort((a,b)=>a-b);
    const median=values.length?(values[(values.length-1)>>1]+values[values.length>>1])/2:null;
    const mirror=r?.mode==="anchored"&&!!r.fit.back;
    const mode=!r?"未显示":r.mode==="stereo"?"双目拟合":view.only?"已隐藏估计":mirror?"镜面＋腕深":"正面＋腕深";
    const info=meta.geometry.reason?[
      ["正面人体点",Object.keys(f.body.front).length],["镜面人体点",Object.keys(f.body.back).length],
      ["正面球拍点",Object.keys(f.observations.front).length],["镜面球拍点",Object.keys(f.observations.back).length],
      ["锚点误差",px(f.anchor_px)]
    ]:[
      ["关节 · 双目 / 估计",paired+" / "+f.estimated.length],["球拍",mode],
      ["腕至握点",cm(r?.grip_gap_m)],["人体回投中位",px(median)],
      ["甜区核对 · "+(mirror?"镜面":"正面"),px(r?.withheld_px[mirror?"back":"front"])]
    ];
    for(const [i,[name,value]] of info.entries()){
      const m=$("stats").children[i];
      m.firstChild.textContent=name;m.lastChild.textContent=value;
    }
    const details=[];
    const p=f.pose_review;
    if(p&&!meta.geometry.reason){
      const from=p.source==="recorded"?meta.pose_review.recorded_model:p.source;
      const source=models[from]||"原记录";
      $("poseSource").dataset.source=p.source;
      $("poseSource").textContent="本帧 · "+source+(p.selected_step==="x_context"?" 扩框":"");
      $("poseGain").disabled=T.nextArm(frames,index,lo,hi,baseline())===null;
      $("armGap").disabled=T.nextGap(frames,index,lo,hi)===null;
      if(p.source!=="recorded"){
        const wrist=f.pair_errors_px[meta.hand+"_wrist"];
        if(p.arm_review?.selected){
          details.push((p.arm_review.selected.startsWith("contrast_")?"同帧增强对比度":"同帧重新裁剪")+"后补回持拍臂");
          if(p.arm_review.confirmed_by)details.push("另一组裁剪也通过了肘腕位置核对");
        }else details.push(!p.before.arm&&p.after.arm?"补回持拍臂":"补回肩髋点");
        if(Number.isFinite(wrist))details.push("持拍腕双目回投 "+px(p.original_wrist_px)+" → "+px(wrist));
      }
      if(!p.after.arm)details.push(armIssue(f)+"，腕迹断开");
      if(p.wrist_adjustment)details.push("稳迹微调 "+num(p.wrist_adjustment.change_mm," mm"));
      if(p.wrist_locked)details.push("已固定高速段峰值");
    }
    if(!meta.geometry.reason){
      $("badge").textContent=paired?"双目 "+paired+" 点"+(!view.only&&f.estimated.length?"   ·   估计 "+f.estimated.length+" 点":""):"";
      if(!r)details.push(reasons[f.racket_reason]||"本帧无可靠球拍");
      if(r?.mode==="anchored")details.push("球拍深度受手腕约束，拍面朝向有歧义");
      if(r?.mode==="stereo")details.push("双视角拟合，拍面正反未判定");
      if(r&&r.grip_gap_m===null)details.push("手腕三维深度未通过检查，不绘制腕拍连线");
      if(f.display_break==="angle")details.push("拍杆转角超过 60°，轨迹在此断开");
      else if(["grip","displacement","identity"].includes(f.display_break))details.push("位移或身份不连续，轨迹在此断开");
      const sources=Object.values(f.racket_sources);
      const windowReview=f.racket_review?.window;
      if(windowReview?.verified_without_new_wrist)details.push("同一双目球拍在移除新增腕深后仍通过拟合");
      if(windowReview?.changed&&windowReview.previous==="hidden"){
        details.push(r?.mode==="stereo"?"窗口补检恢复双目球拍":"窗口补检恢复单视角估计");
      }else if(sources.some(s=>s.source==="offline_crop"))details.push("含原片补检");
      else if(sources.some(s=>s.source==="front_crop"))details.push("含记录中的局部检测");
      if(Number.isFinite(windowReview?.step_deg)){
        const {previous_step_deg:before,step_deg:now,previous_grip_step_m:was,grip_step_m:gap}=windowReview;
        if(Number.isFinite(before)&&Math.abs(before-now)>=.05){
          details.push("窗口复核前后拍杆转角 "+num(before,"°")+" → "+num(now,"°"));
          details.push("握点位移 "+cm(was)+" → "+cm(gap));
        }else details.push("相邻帧拍杆转角 "+num(now,"°"));
      }
      details.push("七点标定未独立验证，数值仅供复核");
    }else details.push("二维回放只显示合格观测");
    if(f.pts===null)details.push("无合格源时间，按帧序预览");
    else if(index>lo&&!f.continuous)details.push("源时间或帧号不连续");
    $("caption").textContent=details.join(" · ");
  }
  function paint(){
    if(!report)return;
    const f=frames[index],event=activeEvent();
    $("scrub").value=index;
    $("frame").textContent="F"+f.frame_id;
    $("time").textContent=f.pts===null?"仅帧序":num(f.pts," s",3);
    $("prev").disabled=index===lo;$("next").disabled=index===hi;
    $("contact").textContent=event?"候选触球":"下一候选触球";
    $("contact").disabled=contactIndex()<0;
    $("paired").disabled=T.nextStereo(frames,index,lo,hi)===null;
    $("scrub").setAttribute("aria-valuetext",$("frame").textContent+" "+$("time").textContent);
    world();source();metrics();
  }
  function contactIndex(){
    const event=activeEvent();
    if(event)return T.contact(frames,event);
    const available=meta.events.map(e=>T.contact(frames,e)).filter(i=>i>=lo&&i<=hi);
    return available.find(i=>i>=index)??available[0]??-1;
  }
  function playButton(){
    $("play").setAttribute("aria-label",playing?"暂停":"播放");
    $("play").querySelector("path").setAttribute("d",playing?"M6 4h4v16H6zM14 4h4v16h-4z":"M7 4v16l13-8z");
  }
  function pause(){
    clearTimeout(timer);playing=false;playButton();
  }
  function move(i){
    pause();if(i!==null&&i>=lo&&i<=hi){index=i;paint();}
  }
  function toggle(){
    if(playing){pause();return;}
    if(index===hi)index=lo;
    playing=true;playButton();
    let due=performance.now();
    function tick(){
      if(!playing)return;
      paint();
      if(index===hi&&!$("loop").checked){pause();return;}
      const next=index===hi?lo:index+1;
      due+=T.delay(frames[index],frames[next])/Number($("speed").value);
      // Never skip source records in order to catch up with a slow renderer.
      timer=setTimeout(()=>{index=next;tick();},Math.max(0,due-performance.now()));
    }
    tick();
  }
  function selectEvent(event){
    pause();selected=event;
    [lo,hi]=T.extent(frames,event);
    index=T.preferred(frames,meta.events,event);
    $("scrub").min=lo;$("scrub").max=hi;$("play").disabled=lo===hi;
    for(const button of $("events").children)
      button.setAttribute("aria-pressed",String(button.dataset.event===String(event?.event_id??"")));
    const ref=compareEvent();
    const active=activeEvent();
    $("compare").replaceChildren(new Option("对照另一拍",""));
    for(const [j,e] of meta.events.entries()){
      const i=T.contact(frames,e);
      if(e!==event&&i>=0&&Number.isFinite(frames[i].pts))$("compare").add(new Option("对照 · "+label(e),j));
    }
    if(ref&&ref!==active)$("compare").value=String(meta.events.indexOf(ref));
    $("compare").disabled=$("compare").options.length<2;
    if(!$("coverage").hidden){
      const c=T.coverage(frames,lo,hi);
      $("recipe").textContent=meta.racket_supplement?"旧版 → 复用 → 补检":"旧版 → 复用";
      $("coverageCount").textContent="双目 "+c.before+" → "+(meta.racket_supplement?c.reuse+" → ":"")+c.stereo+" / "+(hi-lo+1)+" 帧";
      $("linkCount").textContent="相邻连线 "+c.oldLinks+" → "+c.links+" 对";
      $("gain").disabled=T.nextStereo(frames,index,lo,hi,true)===null;
    }
    if(!$("poseCoverage").hidden){
      const {before,after}=T.poseCoverage(frames,lo,hi,baseline());
      const range=k=>(before[k]===after[k]?"":before[k]+" → ")+after[k];
      $("skeletonCount").textContent="骨架 "+range("skeleton")+" / "+(hi-lo+1);
      $("armCount").textContent="持拍臂 "+range("arm")+" / "+(hi-lo+1);
      $("armLinks").textContent="连续臂帧 "+range("links")+" 对";
    }
    view.center=S.center(frames.slice(lo,hi+1));
    strip();paint();
  }
  function audit(){
    const s=meta.summary,g=meta.geometry,a=g.calibration;
    $("audit").replaceChildren();
    function card(title,...lines){
      const c=node("article","",$("audit"));node("h2",title,c);
      for(const line of lines)if(line)node("p",line,c);
    }
    card("本段覆盖 · "+s.frames+" 帧",
      "通过几何检查 "+s.geometry_frames+" 帧，双肩与双髋齐全 "+s.torso_frames+" 帧。双目关节点 "+s.paired_joints+" 个，单视角估计 "+s.inferred_joints+" 个。",
      "球拍双目 "+s.stereo+" 帧，正面约束 "+s.anchored_by_view.front+" 帧，镜面约束 "+s.anchored_by_view.back+" 帧，隐藏 "+s.hidden+" 帧。时间轴上绿色为双目，黄色为约束估计，圆点为候选触球，红线为拍杆突变。",
      "可用源时间 "+s.time_qualified+" 帧。"+(meta.preview.original_pixels?"同步画面来自原片同帧裁剪。握拍特写保留原片像素，只在该视角观测到握点时显示。":"合成录像按逐帧写入顺序显示，不能作为回投底图。"));
    card("镜面虚拟双目",
      g.reason?reasons[g.reason]+"，本段仅展示二维观测。":"正面和镜中同一人体来自同一源帧。绕镜平面反射相机，使用冻结的内参与畸变模型。",
      a?"七点回投均方根 "+px(a.rms_reprojection_px)+"，肩髋膝检查中位 "+px(g.anchor_median_px)+"。机位点对应"+(g.correspondence_confirmed?"已确认":"未确认")+"，相机高度"+(g.height_status==="provisional"?"为暂定值":"以快照为准")+"。":"",
      "坐标单位为米，A 为原点，X 沿 AB，Y 朝向相机，Z 向下。网格间隔 0.5 米。回投误差是图像一致性检查，不能换算为三维精度。");
    const p=meta.pose_review;
    if(p&&!g.reason)card("人体姿态 · "+(models[p.recorded_model]||"原始记录"),
      "至少三个肩髋点具有直接双目观测才计为骨架。在此基础上，持拍侧肩、肘、腕齐全才计为完整持拍臂。腕迹只连接帧号和源时间都连续的完整臂帧。",
      "本段 "+p.triggered+" 帧触发复核，复用已有 M 记录 "+p.reused_m+" 帧，M 新推理 "+p.m.calls+" 次，X 常规精修 "+(p.x.calls-p.x.retries-(p.arm_review?.calls||0))+" 次，另做扩框 "+p.x.retries+" 次。",
      p.arm_review&&!p.reason?"持拍臂从原始 "+p.before.arm.frames+" 帧到 M + X 的 "+p.arm_review.baseline.arm.frames+" 帧。再复查 "+p.arm_review.frames+" 帧，共 "+p.arm_review.calls+" 次双视角推理，补回 "+p.arm_review.accepted+" 帧。":"",
      p.stabilization?"稳迹仅微调已通过的连续双目腕点，最多移动 "+num(p.stabilization.max_change_mm," mm")+"。勾选「稳迹前」可对照浅黄色虚线。":"",
      "最终采用 M "+p.m.selected+" 帧、X "+p.x.selected+" 帧。"+(p.m.calls||p.x.calls?"姿态复核用时 "+num(p.elapsed_ms/1000," 秒")+"，含加载、解码和骨架重算。":"本次未重新运行姿态模型。"),
      "各帧保留同一模型的正面和镜面。精修仍需通过身份、回投和骨长检查。上方球拍覆盖对比均使用当前选择的人体姿态。");
    card("身体与球拍",
      "左右按人体自身区分。双目点受骨长与短时运动约束，黄色虚线为单视角估计。灰色腕握连线仅示意两点间距。仅双目模式会隐藏估计，统计仍按全部候选计算。",
      "头部椭圆仅作示意。两耳都能做双目定位时画实线。借用耳点深度或本段耳间距时画虚线，头部中心不计入关节数。",
      "假设拍长 "+cm(meta.racket_length_m)+"，拍宽和握点来自通用模板。腕至握点中位 "+cm(s.grip_gap_m.median)+"，这段距离不能证明手掌接触。",
      "相邻连线只用于回放，包含腕深估计。源帧号、时间或身份不连续，拍杆转角超过 60°，或位移过大时断开。仅双目模式只连接两端均为双目的帧。",
      "球拍双目拟合回投 RMS 中位，正面 "+px(s.racket_fit.stereo.front.rms_px.median)+"，镜面 "+px(s.racket_fit.stereo.back.rms_px.median)+"。甜区不参与数值拟合，仍来自同一检测模型。");
    card("复核与操作",
      "拖动旋转，滚轮缩放，双击复位。光路视图可选关节，核对同一源帧的两个位置。空格播放，方向键逐帧。对照按相对候选触球的源时间就近匹配，遇到缺帧或不连续时间会断开。候选触球并未证实真实触球。",
      (meta.racket_supplement?.crops?"对 "+meta.racket_supplement.frames+" 帧原片做了离线球拍补检。":"球拍使用已保存的检测记录。")+
      (meta.page===null?"":"页面分段计算，边界处不借用相邻段的姿态。"),
      meta.racket_supplement?.contact_window?.frames?
        "其中 "+meta.racket_supplement.contact_window.frames+" 帧做了候选触球窗口复核。窗口前后对比以常规补检为起点，时间轴上排仍是最初版本。":"",
      meta.racket_supplement?.arm_recheck?
        "持拍臂补回后，另有 "+meta.racket_supplement.arm_recheck.frames+" 帧重新核对双目拍框，"+
        meta.racket_supplement.arm_recheck.stereo+" 帧通过。":"",
      "录像 "+meta.hashes.video.slice(0,12)+" · 逐帧 "+meta.hashes.frame_journal.slice(0,12)+
      (a?" · 机位 "+a.profile_sha256.slice(0,12):"")+" · 算法 "+meta.build.code_sha256.slice(0,12));
  }
  function init(data){
    if(data?.schema!=="tennis.motion-3d.v1"||!data.frames?.length||data.images?.length!==data.frames.length)
      throw new Error("复盘数据格式或画面数量不一致");
    report=data;({frames,meta}=data);
    const flat=!!meta.geometry.reason,raw=meta.preview.original_pixels;
    if(!embedded&&raw&&sid&&$("file-motion")){
      $("file-motion").href="/static/file_motion.html?session_id="+encodeURIComponent(sid);
      $("file-motion").hidden=false;
    }
    view={zoom:1,angles:S.presets.oblique,only:false,trail:true,split:false};
    readImage=MotionSource.loader(report,()=>{if(report===data)source();});
    $("session").textContent=[meta.stream_id,
      Number.isFinite(meta.recorded_at)?new Date(meta.recorded_at*1000).toLocaleString("zh-CN",{hour12:false}):"",
      frames.length+" 帧"].filter(Boolean).join("  ·  ");
    $("title").textContent=flat?"二维观测复盘":"3D 动作复盘";
    $("warning").hidden=!flat;
    $("warning").textContent=flat?reasons[meta.geometry.reason]+"。已保留原始二维观测，不推算三维姿态。":"";
    $("sceneTitle").textContent=flat?"双视角观测":"镜面双目";
    $("sourceTitle").textContent=raw?"原片同步":"写入顺序回放";
    $("badge").textContent="";
    $("layers").hidden=$("crop").hidden=!raw;
    $("crop").value="both";$("trail").checked=true;$("only").checked=false;
    $("layout").value="overlay";$("compare").replaceChildren();
    $("compare").parentElement.hidden=flat||!meta.summary.time_qualified;
    for(const id of ["presets","zoom","paired"])$(id).hidden=flat;
    $("worldKey").hidden=flat;
    $("coverage").hidden=$("trackLabels").hidden=flat||!meta.racket_comparison;
    $("prior").checked=false;
    $("refine").hidden=!!embedded||!meta.can_refine_racket;
    $("refine").textContent=meta.racket_supplement?"关闭球拍补检":"补检球拍";
    const p=meta.pose_review;
    $("poseCoverage").hidden=$("wristLabel").hidden=flat||!p;
    $("wristTrail").checked=!!p;
    $("initialLabel").hidden=!p?.stabilization?.adjusted||flat;
    $("initialTrail").checked=false;
    $("armBaseline").hidden=baseline()!=="cascade";
    $("poseNote").hidden=true;
    if(p&&!flat){
      $("poseMode").value=p.mode;
      $("poseMode").hidden=!!embedded||!!p.reason;
      $("poseRecipe").hidden=!$("poseMode").hidden;
      $("poseRecipe").textContent=p.reason?"仅原始记录":$("poseMode").selectedOptions[0].text;
      const warnings=[];
      if(p.mode!=="recorded"&&p.reason)warnings.push(poseIssues[p.reason]||"本段不能重新检测");
      for(const key of ["m","x"]){
        const problem=p[key].unavailable;
        if(problem)warnings.push(models[key]+" "+(poseIssues[problem]||"不可用")+"，保留已通过的观测");
      }
      const skipped=Object.values(p.skipped).reduce((a,b)=>a+b,0);
      if(skipped)warnings.push(skipped+" 帧缺少可信人物定位、裁剪或源时间，沿用记录");
      $("poseNote").textContent=warnings.join(" · ");
      $("poseNote").hidden=!warnings.length;
    }
    $("rayKey").hidden=true;
    $("compareStatus").hidden=$("badge").hidden=false;
    $("world").style.touchAction=flat?"auto":"none";
    $("world").style.cursor=flat?"default":"";
    for(const button of $("layers").querySelectorAll("[data-layer]"))
      button.hidden=flat&&["both","projected"].includes(button.dataset.layer);
    layer=!raw?"clean":flat?"observed":"both";
    press("layers","layer",layer);press("presets","view","oblique");
    $("imageKey").textContent=!raw?"合成录像 · 无源像素回投":flat?"● 原始观测":"● 观测点　○ 三维回投";
    $("pages").hidden=!!embedded||meta.total<=meta.page_size;
    $("earlier").disabled=!meta.offset;
    $("later").disabled=meta.offset+frames.length>=meta.total;
    $("page").textContent=(meta.offset+1)+"–"+(meta.offset+frames.length)+" / "+meta.total;
    $("events").replaceChildren();
    for(const e of [null,...meta.events]){
      if(e&&!e.observed)continue;
      const b=node("button",e?label(e):meta.total===frames.length?"全部":"整段",$("events"));
      b.dataset.event=e?.event_id??"";
      if(e){
        node("small",strokes[e.stroke_type]||e.stroke_type||"未分类",b);
        b.title="F"+e.start_frame+" 至 F"+e.end_frame+"，双目球拍 "+e.stereo+" 帧";
      }
      b.onclick=()=>selectEvent(e);
    }
    $("stats").replaceChildren();
    for(let i=0;i<5;i++){
      const n=node("div","",$("stats"));n.className="metric";node("span","",n);node("strong","",n);
    }
    audit();
    $("loading").hidden=true;$("player").hidden=$("details").hidden=$("export").hidden=false;
    selectEvent(null);
    const target=new URLSearchParams(location.hash.slice(1)).get("frame");
    if(target!==null&&/^\d+$/.test(target))move(frames.findIndex(f=>f.frame_id===Number(target)));
  }
  async function load(page=0,refine=false,pose=$("poseMode").value){
    const prior=page===loadedPage?report:null;
    const position=index,shot=selected?.event_id;
    pause();loadedPage=page;report=null;
    $("player").hidden=$("retry").hidden=$("details").hidden=$("export").hidden=true;
    $("loading").hidden=document.querySelector(".spinner").hidden=false;
    $("message").textContent=refine?"正在复核姿态和补检球拍":pose==="recorded"?"正在核对录像和逐帧记录":"正在离线复核三维骨架";
    $("hint").textContent=refine?"本机离线处理可能需要约一分钟。启动分析时会自动让出资源。":
      pose==="arm"?"M 和 X 复核后，仅对缺失持拍臂的原片帧重新裁剪，随后按源时间稳定腕迹。启动实时分析时自动让出资源。":
      pose==="cascade"?"优先复用已通过的观测，M 复核后仍有缺口才用 X 精修。启动实时分析时自动让出资源。":
      "复盘只在本机处理，不会改写训练记录。";
    function restore(data){
      init(data);
      if(!prior||prior.meta.hashes.frame_journal!==meta.hashes.frame_journal)return;
      const e=meta.events.find(x=>x.event_id===shot);
      if(e)selectEvent(e);
      move(position);
    }
    try{
      if(embedded){init(JSON.parse(embedded.textContent));return;}
      if(!sid)throw new Error("请从训练复盘中选择已完成的场次，再打开三维复盘。");
      $("back").hidden=false;$("back").href="/astra?session_id="+encodeURIComponent(sid);
      const config=await fetch("/api/config",{cache:"no-store"});
      if(!config.ok)throw new Error("无法连接本机控制面板。");
      const {token}=await config.json();
      const response=await fetch("/api/motion-3d",{method:"POST",
        headers:{"Content-Type":"application/json","X-Control-Token":token},
        body:JSON.stringify({session_id:sid,page,refine_racket:refine,pose_review:pose})});
      const data=await response.json();
      if(!response.ok)throw new Error(data.error||"暂时无法生成复盘。");
      restore(data);
    }catch(e){
      if(prior){
        restore(prior);
        $("warning").textContent=e.message+" 已保留上次结果。";
        $("warning").hidden=false;
        return;
      }
      report=null;$("player").hidden=$("details").hidden=$("export").hidden=true;
      $("loading").hidden=false;document.querySelector(".spinner").hidden=true;
      $("message").textContent="当前无法载入复盘";
      $("hint").textContent=e.message;
      $("retry").hidden=!!embedded||!sid;
    }
  }
  $("earlier").onclick=()=>load(loadedPage-1);
  $("later").onclick=()=>load(loadedPage+1);
  $("retry").onclick=()=>load(loadedPage);
  $("refine").onclick=()=>load(loadedPage,!meta.racket_supplement);
  $("poseMode").onchange=()=>load(loadedPage,!!meta.racket_supplement);
  $("poseGain").onclick=()=>move(T.nextArm(frames,index,lo,hi,baseline()));
  $("armGap").onclick=()=>move(T.nextGap(frames,index,lo,hi));
  $("initialTrail").onchange=world;
  $("wristTrail").onchange=world;
  $("export").onclick=()=>{
    const blob=new Blob([JSON.stringify({schema:report.schema,meta,frames})],{type:"application/json"});
    const a=document.createElement("a");
    a.href=URL.createObjectURL(blob);a.download="motion-3d-"+frames[0].frame_id+"-"+frames.at(-1).frame_id+".json";
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  $("details").onclick=()=>{$("evidence").open=true;$("evidence").scrollIntoView({behavior:"smooth"});};
  $("play").onclick=toggle;
  $("next").onclick=()=>move(index+1);$("prev").onclick=()=>move(index-1);
  $("contact").onclick=()=>move(contactIndex());
  $("paired").onclick=()=>move(T.nextStereo(frames,index,lo,hi));
  $("gain").onclick=()=>move(T.nextStereo(frames,index,lo,hi,true));
  $("scrub").oninput=e=>move(Number(e.target.value));
  $("speed").onchange=()=>{if(playing){pause();toggle();}};
  $("compare").onchange=()=>{
    if(compareEvent())view.prior=$("prior").checked=false;
    world();
  };
  $("prior").onchange=()=>{
    view.prior=$("prior").checked;
    if(view.prior)$("compare").value="";
    world();
  };
  $("layout").onchange=()=>{view.split=$("layout").value==="split";world();};
  $("crop").onchange=source;
  $("landmark").onchange=()=>{world();source();};
  $("trail").onchange=()=>{view.trail=$("trail").checked;world();};
  $("only").onchange=()=>{view.only=$("only").checked;paint();};
  for(const b of $("layers").querySelectorAll("button"))b.onclick=()=>{
    layer=b.dataset.layer;press("layers","layer",layer);source();
  };
  function preset(key){
    view.rays=key==="rays";
    $("worldKey").hidden=$("zoom").hidden=$("badge").hidden=$("compareStatus").hidden=view.rays;
    $("rayKey").hidden=!view.rays;
    $("compare").parentElement.hidden=view.rays||!meta.summary.time_qualified;
    $("world").style.cursor=view.rays?"default":"";
    $("world").style.touchAction=view.rays?"auto":"none";
    if(!view.rays)view.angles=S.presets[key];
    view.zoom=1;press("presets","view",key);world();source();
  }
  for(const b of $("presets").querySelectorAll("button"))b.onclick=()=>preset(b.dataset.view);
  function zoom(factor){
    view.zoom=T.clamp(view.zoom*factor,.5,4);world();
  }
  $("reset").onclick=()=>preset("oblique");
  $("plus").onclick=()=>zoom(1.18);$("minus").onclick=()=>zoom(1/1.18);
  const canvas=$("world");
  canvas.ondblclick=()=>{if(report&&!meta.geometry.reason)preset("oblique");};
  canvas.addEventListener("wheel",e=>{
    if(!report||meta.geometry.reason||view.rays||e.ctrlKey)return;
    e.preventDefault();zoom(Math.exp(-e.deltaY*.0015));
  },{passive:false});
  let drag;
  canvas.onpointerdown=e=>{
    if(!report||meta.geometry.reason||view.rays||!e.isPrimary||e.button!==0)return;
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,angles:view.angles};
  };
  canvas.onpointermove=e=>{
    if(!drag||!canvas.hasPointerCapture(e.pointerId))return;
    view.angles=[drag.angles[0]+(e.clientX-drag.x)*.011,
      T.clamp(drag.angles[1]+(e.clientY-drag.y)*.009,-1.45,Math.PI/2)];
    press("presets","view",null);world();
  };
  canvas.onlostpointercapture=()=>{drag=null;};
  document.addEventListener("keydown",e=>{
    if(!report||e.altKey||e.ctrlKey||e.metaKey||e.target.matches("select,textarea,input[type=checkbox]"))return;
    if(e.code==="Space"&&!e.target.matches("button,a,summary")){e.preventDefault();toggle();}
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();move(index+(e.key==="ArrowLeft"?-1:1));}
  });
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
  new ResizeObserver(()=>{if(report){strip();world();source();}}).observe($("world"));
  new ResizeObserver(()=>source()).observe($("image"));
  load();
})();
