"use strict";
const el = id => document.getElementById(id);
const escapeText = value => String(value ?? "").replace(/[&<>"']/g, s => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[s]);
const priority = {required:"必须复核", recommended:"建议复核", sample:"抽查", automatic:"自动完成", reviewed:"已人工处理"};
const side = {Forehand:"正手", Backhand:"反手", "Two-Handed Backhand":"双反", Unknown:"未知", Unclear:"不明确", Volley:"截击", Serve:"发球"};
const dimensions = {preparation:"准备与引拍",positioning:"移动到位",contact:"击球位置",coordination:"身体协调",recovery:"随挥与回位"};
const verdict = {support:"支持", conflict:"存在冲突", uncertain:"证据不足", valid:"有效挥拍",invalid:"排除事件"};
const actionNames = {confirm:"已确认",correct:"已修改",reject:"已拒绝，保留原始事件",insufficient:"证据不足"};
const stages = {calibration:"校订动作",recompute:"本地重算",coaching:"五维评估",audit:"复查证据"};
const followUp = {pending:"待观察",continue:"继续练习",adjust:"调整练习",complete:"结束任务"};
let token, sessions=[], current, times={}, frames=[], selected, timer, serial=0;
const sid = () => el("session").value;
const video = el("video");
async function get(url, options) {
  const response=await fetch(url,options), data=await response.json();
  if(!response.ok) throw Error(data.message || data.error || "读取失败");
  return data;
}
function request(operation, extra={}) {
  return get("/api/astra",{method:"POST", headers:{"Content-Type":"application/json","X-Control-Token":token},
    body:JSON.stringify({operation,session_id:sid(),revision_id:current?.revision_id,case:selected,include_practice:true,...extra})});
}
function fail(e){el("error").textContent=e.message;el("error").hidden=false;}
function showFrame(n,force=false){
  if(n==null||!Object.hasOwn(times,n))return;
  const label="F"+n+" · "+(current?.media_kind==="recording"?"回放 ":"")+times[n].toFixed(3)+" s";
  if(!force&&el("time").textContent===label)return;
  el("time").textContent=label;
  for(const button of [...el("frames").children,...el("anchors").children]) button.classList.toggle("active",Number(button.dataset.frame)===n);
}
function jump(n){
  if(!Object.hasOwn(times,n))return;
  stopReplay();
  video.pause();
  video.currentTime=times[n];
  showFrame(n,true);
}
function frameIndex(){
  let i=frames.findIndex(n=>times[n]>video.currentTime+.0005);
  return i<0?frames.length-1:Math.max(i-1,0);
}
let replay=null;
function replayStatus(message){
  const status=el("replay-status");
  status.hidden=!message;
  status.textContent=message;
}
function stopReplay(message=""){
  const run=replay;
  replay=null;
  if(run){
    cancelAnimationFrame(run.tick);
    clearTimeout(run.timeout);
    video.pause();
    video.playbackRate=run.rate;
    el("drill-link").classList.remove("playing");
    el("drill-link").textContent=run.label;
  }
  replayStatus(message);
}
function updateFrame(){
  if(replay && !video.seeking && video.currentTime>=times[replay.end]-.0005){
    const {end,id}=replay;
    jump(end);
    replayStatus(`第 ${id} 拍回放完成 · 已停在结束帧 F${end}`);
    return;
  }
  showFrame(frames[frameIndex()]);
}
video.ontimeupdate=updateFrame;
video.onended=updateFrame;
video.onpause=()=>{
  if(!video.paused||!replay)return;
  updateFrame();
  if(replay)stopReplay("回放已暂停，可逐帧查看或重新回看。");
};
function waitForPlayback(run,message){
  replayStatus(message);
  clearTimeout(run.timeout);
  run.timeout=setTimeout(()=>{
    if(replay===run)stopReplay("加载超时，请重试或逐帧查看。");
  },8000);
}
video.onwaiting=()=>{if(replay)waitForPlayback(replay,"正在缓冲本拍视频…");};
video.onplaying=()=>{
  if(!replay){replayStatus("");return;}
  clearTimeout(replay.timeout);
  replayStatus(`正在慢放第 ${replay.id} 拍 · F${replay.start} – F${replay.end}`);
};
async function playSwing(start,end,id){
  if(replay){stopReplay("回放已暂停，可逐帧查看或重新回看。");return;}
  const button=el("drill-link");
  const run=replay={id,start,end,rate:video.playbackRate,label:button.textContent};
  button.textContent=`Ⅱ 暂停第 ${id} 拍`;
  button.classList.add("playing");
  waitForPlayback(run,"正在加载本拍视频…");
  const tick=()=>{
    if(replay!==run)return;
    updateFrame();
    if(replay===run)run.tick=requestAnimationFrame(tick);
  };
  try{
    video.currentTime=times[start];
    video.playbackRate=.5;
    showFrame(start);
    await video.play();
    if(replay!==run)return;
    tick();
  }catch{
    if(replay===run)stopReplay("无法开始回放，请重试或使用视频播放键。");
  }
}
function hideReplay(){
  stopReplay();
  video.onloadedmetadata=null;
  el("drill-link").hidden=el("practice-link").hidden=true;
}
function replayControls(row,[start,,end]){
  const button=el("drill-link");
  if(Number.isInteger(start)&&Number.isInteger(end)&&times[end]>times[start]&&!video.hidden){
    button.hidden=false;
    button.disabled=!video.readyState;
    button.textContent=button.disabled?"正在加载视频…":`▶ 回看第 ${row.case.case} 拍 · 0.5×`;
    button.onclick=()=>playSwing(start,end,row.case.case);
  }
  if(current.source==="manual"&&current.practice||!current.manual&&row.advice_active&&activeCoach(row)?.focus!=="none"&&!pending(row)){
    const plan=el("practice-link");
    plan.hidden=false;
    plan.textContent=current.source==="manual"?"签分练习与复测 ↓":`查看练习 · ${dimensions[activeCoach(row).focus]} ↓`;
    plan.onclick=()=>{
      const target=el("practice-plan");
      if(!target)return;
      stopReplay();
      video.pause();
      target.focus({preventScroll:true});
      target.scrollIntoView({block:"center"});
    };
  }
}
el("prev").onclick=()=>jump(frames[frameIndex()-1]);
el("next").onclick=()=>jump(frames[frameIndex()+1]);
function options(data, value){return Object.entries(data).map(([k,v])=>`<option value="${escapeText(k)}" ${k===value?"selected":""}>${escapeText(v)}</option>`).join("");}
const activeCoach=row=>row.reassessment?.coaching||row.coaching;
const effective=row=>current.events.find(e=>e.event_id===row.event_id);
const pending=row=>(current.pending||[]).includes(row.case.case);
const conflict=row=>Boolean(row.reassessment&&!row.advice_active);
const triple=e=>[e.start_frame,e.contact_frame,e.end_frame];
const frameLabel=n=>Number.isInteger(n)?"F"+n:"待定";
const formatFrames=arr=>arr.map(frameLabel).join(" / ");
function rowTag(row){
  if(pending(row))return ["recommended","待重评"];
  if(conflict(row))return ["required","重评存疑"];
  if(row.human)return ["reviewed",actionNames[row.human.action].split("，")[0]];
  if(row.readonly)return ["automatic",current.source==="manual"?"已定稿":"原始检测"];
  return [row.priority,priority[row.priority]];
}
function reportRows(){
  if(current.items)return current.items;
  return current.events.map((e,i)=>({case:{case:i+1,original:triple(e)},event_id:e.event_id,readonly:true}));
}
function requestedCase(query){
  const id=query.get("event_id");
  if(id===null)return Number(query.get("case"));
  const match=reportRows().find(row=>Number.isSafeInteger(row.event_id)&&String(row.event_id)===id);
  if(!match)el("notice").textContent="当前版本已找不到指定动作，已打开本场列表，请按源帧核对。";
  return match?.case.case;
}
function matchesQueue(row,filter){
  return filter==="all"||row.readonly||filter===row.priority||
    (filter==="pending"&&pending(row))||(filter==="conflict"&&conflict(row));
}
function renderTasks(filter){
  const bar=el("review-tasks");
  const rows=current.manual?[]:current.items||[];
  const groups=[["required","必须复核"],["conflict","重评存疑"],["pending","待重评"],["recommended","建议复核"],["sample","抽查"]];
  const tasks=groups.map(([key,label])=>[key,label,rows.filter(r=>matchesQueue(r,key)).length])
    .filter(([, ,count])=>count);
  bar.hidden=!rows.length||(!tasks.length&&filter==="all");
  if(bar.hidden)return;
  tasks.unshift(["all","全部",rows.length]);
  bar.innerHTML=tasks.map(([key,label,count])=>
    `<button type="button" data-filter="${key}" aria-controls="queue" aria-pressed="${key===filter}">${label} · ${count}</button>`).join("");
  for(const button of bar.children)button.onclick=()=>{
    el("filter").value=button.dataset.filter;
    showQueue();
  };
}
function showQueue(){
  const filter=el("filter").value;
  renderTasks(filter);
  const rows=reportRows().filter(r=>matchesQueue(r,filter));
  if(!rows.some(r=>r.case.case===selected))selected=rows[0]?.case.case;
  if(typeof history!=="undefined"&&typeof URL!=="undefined"&&typeof location!=="undefined"&&location.href&&sid()){
    const url=new URL(location.href);
    if(!url.searchParams.has("view")||url.searchParams.get("view")==="review"){
      url.searchParams.set("session_id",sid());
      if(selected)url.searchParams.set("case",selected);else url.searchParams.delete("case");
      if(filter&&filter!=="all")url.searchParams.set("filter",filter);else url.searchParams.delete("filter");
      url.searchParams.delete("event_id");
      history.replaceState(null,"",url);
    }
  }
  el("queue").innerHTML=rows.map(r=>{
    const event=effective(r), [tone,label]=rowTag(r);
    return `<button class="${selected===r.case.case?"active":""}" aria-pressed="${selected===r.case.case}" data-case="${r.case.case}">
     <b>第 ${r.case.case} 拍 · ${side[event?.stroke_type||r.calibration?.stroke]||"未知"}</b>
     <small>${event?frameLabel(event.contact_frame):"未纳入"}</small>
     <span class="tag ${tone}">${label}</span></button>`;
  }).join("")||"此队列暂无拍次";
  for(const b of el("queue").children)b.onclick=()=>openCase(Number(b.dataset.case));
  const row=rows.find(r=>r.case.case===selected);
  if(!row){
    hideReplay();
    video.pause?.();
    el("detail").textContent="当前筛选下没有拍次";
    el("frames").textContent=el("anchors").textContent="";
    return;
  }
  detail(row);
}
function openCase(id){
  selected=id;
  showQueue();
  el("review-tools").scrollIntoView({block:"start"});
}
function positionVideo(row,actual,refs){
  hideReplay();
  video.pause?.();
  const points=actual?triple(actual):row.case.original;
  if(current.media_kind==="clip"){
    // Manual revisions can renumber or add events. Never attach a clip by list position.
    const eventId=current.source==="raw"?actual?.event_id:actual?.source_event_id;
    video.onerror=null;
    video.removeAttribute("src");
    el("transport").hidden=true;
    if(current.clip_event_ids.includes(eventId)){
      video.hidden=false;
      el("media-error").hidden=true;
      video.onerror=()=>noVideo("本拍的直播片段无法播放，请核对本机录像文件。");
      video.src="/api/astra/video?media=clip&session_id="+encodeURIComponent(sid())+"&event_id="+eventId;
    }else noVideo("本拍没有对应的直播片段，可切换其他拍次查看。");
    replayControls(row,points);
    return;
  }
  const names=["开始","触球","结束"];
  el("anchors").innerHTML=points.map((n,i)=>`<button data-frame="${n}" ${Object.hasOwn(times,n)?"":"disabled"}>
    ${names[i]} <b>${frameLabel(n)}</b></button>`).join("");
  el("frames").innerHTML=refs.filter(n=>Object.hasOwn(times,n)).map(n=>`<button data-frame="${n}">F${n}</button>`).join("");
  el("evidence").hidden=!el("frames").children.length;
  for(const id of ["anchors","frames"])for(const b of el(id).children)b.onclick=()=>jump(Number(b.dataset.frame));
  const anchor=points[1]??points[0];
  replayControls(row,points);
  if(video.readyState)jump(anchor);
  else video.onloadedmetadata=()=>{
    video.onloadedmetadata=null;
    jump(anchor);
    replayControls(row,points);
  };
}
function measures(event){
  if(!event)return "";
  const units={deg_2d:"°",image_plane_deg:"°",body_width:" 体宽","px/s":" px/s"};
  const rows=(event.measurements||[]).filter(m=>Number.isFinite(m.value));
  return `<details class="block"><summary>二维观测与阶段时长</summary>
    <p class="muted">按当前边界计算 · 投影观测不作为正式评分</p>
    ${Number.isFinite(event.seconds)?`<p>开始到结束 · ${event.seconds.toFixed(3)} 秒</p>`:""}
    ${rows.map(m=>`<div class="measure"><span>${escapeText(m.label)}</span><b>${m.value.toFixed(1)}${escapeText(units[m.unit]??m.unit)}</b>
      <small>${escapeText(m.method_label)} · ${m.sample_count??"—"} 个观测</small></div>`).join("")||"暂无合格二维观测"}</details>`;
}
function overview(){
  const d=current, all=d.items||[], hits=d.events, assessed=all.filter(r=>r.human).length;
  const adopted=d.manual?[]:all.filter(r=>r.advice_active&&activeCoach(r)?.focus!=="none");
  const option=el("session").selectedOptions?.[0];
  const session=sessions.find(s=>s.session_id===sid());
  if(option&&session)option.textContent=sessionLabel({...session,event_count:hits.length});
  const confirmed=hits.filter(e=>e.human_contact_review==="confirmed").length;
  const signed=hits.filter(e=>e.human_practice_score?.status==="coach_confirmed").length;
  const types=[...new Set(hits.map(e=>side[e.stroke_type]||"未知"))];
  const counts=types.map(name=>name+" "+hits.filter(e=>(side[e.stroke_type]||"未知")===name).length).join(" · ");
  const status={finalized:"已定稿",draft:"草稿待核查",none:"未提交"}[d.manual_status]||"未提交";
  const heading=d.stream_id==="court01-main"?"球道 1":(d.stream_id||"训练记录");
  const focus=adopted.map(r=>activeCoach(r).focus);
  const unique=[...new Set(focus)];
  const plans=d.practice?.plans?.filter(p=>!["closed","complete","stale"].includes(p.status))||[];
  const ready=plans.filter(p=>p.targets.some(t=>!t.reason)).length;
  const metrics=[["纳入挥拍",hits.length+" 拍",counts||"暂无有效拍次"],
    d.source==="manual"?["教练签分",signed+" / "+hits.length+" 拍",signed===hits.length&&hits.length?"纳入拍次均已签署":"仅统计正式签署的拍次"]:
    ["逐拍人工复核",all.length?assessed+" / "+all.length:"—",d.manual?"以整段记录为准":all.length?"含排除和证据不足的决定":"未开启逐拍复核"],
    ["整段核查 · "+status,"确认触球 "+confirmed+" 拍",d.source==="manual"?"待确认 "+(hits.length-confirmed)+" 拍":"人工签署评分 "+signed+" 拍"],
    d.source==="manual"?["签分练习",plans.length+" 项",plans.length?(ready?ready+" 项可复测":"等待同条件的下一场"):signed?"在已签署拍次安排练习":"等待教练签分"]:
    ["可用练习",adopted.length+" 拍",unique.map(k=>dimensions[k]).join(" · ")||"暂无可用练习"]];
  el("summary").innerHTML=`<div class="meta"><b>${escapeText(heading)}</b><span>${d.source==="manual"?"整段人工定稿":assessed?"已采用人工修订":d.source==="ai"?"Astra 复核版":"原始检测"}</span>
   ${d.updated_at?`<span>更新于 ${new Date(d.updated_at*1000).toLocaleString('zh-CN',{hour12:false})}</span>`:""}</div>
   <div class="stats">${metrics.map(([label,value,hint])=>`<div><small>${label}</small><strong>${value}</strong><small>${hint}</small></div>`).join("")}</div>`;
  el("reassess-panel").hidden=!d.pending?.length||d.manual||d.can_review===false;
  el("reassess-title").textContent="有 "+(d.pending?.length||0)+" 拍待重评，人工修订已锁定";
  el("reassess").disabled=!d.configured||d.can_review===false;
  el("filter").hidden=!all.length;
  el("overview").hidden=false;
}
function trainingView(r){
  const c=activeCoach(r), t=r.training;
  if(!r.advice_active||c.focus==="none"||current.manual)return "";
  const base=sessions.find(x=>x.session_id===sid());
  if (!base || (base.training_status && base.training_status!=="eligible")) return "";
  if(current.practice?.canonical===false)return '<p class="block">请在学员成长中选择当前采用的有效原片建立复测。</p>';
  if(base.player_id==="default")return '<p class="block">请先在<a href="/player-compare?view=history">历史管理</a>中绑定学员，再安排复测。</p>';
  const targets=current.practice?.ai_targets?.[r.case.case]||[];
  const advice=t&&!t.stale?t:c;
  const adjustment=advice.results?.filter(r=>!r.stale&&r.adjustment).at(-1)?.adjustment;
  return `<section class="block" id="practice-plan" tabindex="-1"><h3>下一场 · ${dimensions[c.focus]}</h3>
    <div class="callout">${escapeText(adjustment||advice.drill)}</div>${adjustment?`<small>初始练习　${escapeText(advice.drill)}</small>`:""}<p>${escapeText(advice.check)}</p>
    ${!t||t.stale?`${t?.stale?"<p>基线或学员已变化，重新建立将归档原任务。</p>":""}<label>记录本场喂球与练习条件<input id="conditions" maxlength="500" placeholder="例如定点正手，同高度中速喂球"></label>
      ${r.replay_option?`<label class="baseline"><input type="checkbox" id="use-replay" value="${escapeText(r.replay_option.revision_id)}"> 使用完整标定的重跑结果建立基线（适合新版录像）</label>
      <small>重跑复测标准　${escapeText(r.replay_option.check)}</small>`:""}
      ${current.legacy_geometry?'<p class="muted">原分析只记录了部分机位信息，原基线只能匹配相同旧版标定。</p>':""}
      <div class="decision"><button data-op="plan">建立复测任务</button></div>`:
    `<p>${t.baseline_replay?"完整标定重跑":"原分析"}基线 ${t.baseline.length} 拍 · ${escapeText(t.conditions)}</p>
    ${t.results.map(result=>result.stale?"<p>复测记录已变化，请重新对比。</p>":`<p><a href="${reviewUrl(result.session_id,result.target_position)}" target="_blank" rel="noopener">复测 ${result.after.length} 拍 ↗</a> · 暂定中位分 ${result.before_median} → ${result.after_median} · ${followUp[result.follow_up]||"待观察"}</p><button type="button" data-pair="${escapeText(result.session_id)}">对照两场动作</button> <small>${escapeText(result.practice_note)}${result.adjustment?" · 调整为 "+escapeText(result.adjustment):""}</small>`).join("")}
    <p class="muted">只比较同一学员、机位版本、击球侧和维度的可评拍次。分数变化不能单独证明训练有效。</p>
    ${t.results.filter(result=>!result.stale).at(-1)?.follow_up==="complete"?"<p>本项练习已完成。</p>":targetFields(targets,"ai")}`}
    <p class="plan-message" role="status" hidden></p>
  </section>`;
}
function detail(row){
  const actual=effective(row), saved=row.human;
  const [tone,tag]=rowTag(row);
  const original=row.case.original;
  const currentFrames=actual?triple(actual):[];
  const diff=actual&&!row.case.missing_candidate?currentFrames.map((n,i)=>n===original[i]?"":`${["起点","触球","结束"][i]} ${frameLabel(original[i])} → ${frameLabel(n)}`).filter(Boolean):[];
  const head=`<div class="detail-head"><h2>第 ${row.case.case} 拍 · ${side[actual?.stroke_type||row.calibration?.stroke]||"未知"}</h2>
    <span class="tag ${tone}">${tag}</span></div>
    <p class="anchors-text">${actual?"当前采用　"+formatFrames(currentFrames):"未纳入当前统计"}</p>
    ${diff.length?`<p class="change">${diff.join("　")}</p>`:""}
    ${actual?`<small>${actual.human_contact_review==="confirmed"?"已人工确认触球":"触球帧用于定位，连续帧确认另行记录"}</small>`:""}`;
  if(row.readonly){
    positionVideo(row,actual,[]);
    const review=actual.human_coach_review||{}, score=actual.human_practice_score;
    el("detail").innerHTML=`<section class="block">${head}</section>
      <section class="block"><h3>教练意见</h3><p>${escapeText(review.observed_fact||"暂无人工观察记录")}</p>
      <p>${escapeText(review.suggestion)}</p><small>${score?.status==="coach_confirmed"?"已签署评分 "+escapeText(score.score)+" / 100":"尚未签署正式评分"}</small></section>${signedView(actual)}${measures(actual)}`;
    wirePractice(actual);
    return;
  }
  const c=row.calibration, a=row.reassessment?.audit||row.audit, coach=activeCoach(row), draft=saved?.decision||c;
  const canConfirm=!saved?.decision&&c.verdict!=="uncertain" && (c.verdict!=="valid" || c.contact!=null);
  const refs=[...new Set([...(row.reassessment?.frames||c.evidence),...a.evidence,...Object.values(coach.dimensions).flatMap(d=>d.evidence),saved?.evidence_frame,draft.contact].filter(Number.isInteger))].sort((x,y)=>x-y);
  positionVideo(row,actual,refs);
  const audit=`<h3>${row.reassessment?"重评质检":"初次质检"} · 锚点${verdict[a.calibration]}，评语${verdict[a.coaching]}</h3><p>${escapeText(a.reason)}</p>`;
  el("detail").innerHTML=`<section class="block">${head}
    ${saved?`<div class="callout">${actionNames[saved.action]} · ${escapeText(saved.reviewer)} · 证据 F${saved.evidence_frame}<br>${escapeText(saved.note)}
    ${saved.suggestion&&saved.suggestion!==saved.note?`<br>教练建议 · ${escapeText(saved.suggestion)}`:""}</div>`:""}
    <details ${saved?"":"open"}><summary>初次检测与 AI 校订</summary>
    <p>原始区间 · ${row.case.missing_candidate?"未检出":formatFrames(original)}</p>
    <p>AI 校订 · ${verdict[c.verdict]} · ${formatFrames([c.start,c.contact,c.end])}</p>
    <p>${escapeText(c.observation)}</p>${row.reassessment?"":audit}</details></section>
    ${pending(row)?'<section class="block">修订已生效，旧评分与练习已停用。请按修订重新评估。</section>':
    `<section class="block"><h3>${row.advice_active?"五维暂评":"AI 草稿 · 未采纳"} <small>每项 5 分 · 空项不计分</small></h3>
    ${Object.entries(dimensions).map(([key,label])=>{const d=coach.dimensions[key];return `<div class="score"><span>${label}</span><b>${d.rating??"—"}</b><span>${escapeText(d.observation)} <small>${d.evidence.map(n=>"F"+n).join(" ")}</small></span></div>`;}).join("")}
    <small>${escapeText(coach.limitation)}</small>
    ${row.reassessment?`<div class="audit">${audit}${conflict(row)?"<b>保留人工帧号，存疑项不生成复测任务。</b>":""}</div>`:""}
    </section>`}
    ${trainingView(row)}
    ${measures(actual)}
  ${current.manual?"":`<details ${saved?"":"open"} class="block"><summary>人工复核</summary><div id="review-fields" class="fields">
    <label>审核人（必填）<input id="reviewer" required maxlength="100" value="${escapeText(saved?.reviewer)}"></label>
    <label>证据帧（必填）<input id="proof" type="number" required min="${row.case.original[0]}" max="${row.case.original[2]}" value="${saved?.evidence_frame??draft.contact??original[1]}"></label>
    <label>动作<select id="stroke">${options(side,draft.stroke)}</select></label>
    ${["start","contact","end"].map((k,i)=>`<label>${["开始","触球","结束"][i]}帧<input id="${k}" type="number" min="0" value="${draft[k]??""}"></label>`).join("")}
    <div class="wide flex pick-frame"><button type="button" data-pick="proof">当前帧作证据</button>
      <button type="button" data-pick="contact">当前帧设为触球帧</button></div>
    <label class="wide"><input id="valid" type="checkbox" ${draft.verdict!=="invalid"?"checked":""}> 纳入有效挥拍</label>
    <label class="wide">观察到的事实和视角（必填）<textarea id="note" required maxlength="500" rows="2" placeholder="写明从哪个视角看到了什么，或哪里看不清。">${escapeText(saved?.note)}</textarea></label>
    <label class="wide">替换建议（修改时选填）<input id="suggestion" maxlength="500" value="${escapeText(saved?.suggestion)}"></label></div>
    ${canConfirm||saved?.decision?"":'<p class="review-help">AI 未确定本拍或触球帧。能判断时请补齐帧号并点「保存修改」。看不清时，填写观察说明后点「证据不足」，触球帧可留空。</p>'}
    <div class="decision"><button ${canConfirm?'class="primary"':'disabled'} data-action="confirm">确认 AI 原判</button><button data-action="correct">保存修改</button><button data-action="reject">拒绝 AI 原判</button><button ${canConfirm?'':'class="primary"'} data-action="insufficient">证据不足</button></div>
    <p id="review-error" role="alert" hidden></p><p id="review-saved" role="status" hidden></p>
    <small>确认不等于签署人工五维评分。拒绝会恢复原始事件。更改判断会归档原复测任务。</small></details>`}
  `;
  if(el("target"))el("target").onchange=()=>{
    el("same").checked=false;
    el("practice-plan").querySelector('button[data-pair=""]').hidden=!el("target").value;
  };
  wireAdjustment(el("follow-up"),el("adjustment"));
  keepDraft(el("review-fields"),"feedback",current.event_revision_id);
  keepDraft(el("practice-plan"),"ai-plan",current.revision_id);
  for(const b of el("detail").querySelectorAll("button")){
    if(b.dataset.pair!==undefined)continue;
    if(b.dataset.pick)b.onclick=()=>pickFrame(b.dataset.pick);
    else b.onclick=()=>save(b).catch(e=>{
      if(!b.isConnected)return;
      if(b.dataset.action)reviewError(e.message);
      else practiceMessage(e.message,true);
    });
  }
}
function practiceMessage(text,error=false){
  const message=el("practice-plan")?.querySelector?.(".plan-message");
  if(!message){if(error)fail(Error(text));return;}
  message.hidden=false;message.textContent=text;
  message.setAttribute("role",error?"alert":"status");
  message.scrollIntoView({block:"nearest"});
}
function reviewError(message,fields=[]){
  el("review-saved").hidden=true;
  const panel=el("review-error");
  panel.textContent=message;
  panel.hidden=!message;
  for(const input of el("detail").querySelectorAll("input,textarea")){
    input.setAttribute("aria-invalid",String(fields.includes(input.id)));
  }
  if(message)panel.scrollIntoView?.({block:"nearest"});
}
function pickFrame(field){
  if(!video.readyState)return reviewError("请等待原片加载完成。");
  video.pause();
  const n=frames[frameIndex()];
  if(n==null)return reviewError("当前画面无法定位到源帧。");
  el(field).value=String(n);
  el(field).dispatchEvent?.(new Event("input"));
  reviewError("");
}
function validateReview(data){
  const row=current.items.find(r=>r.case.case===selected);
  const [first,,last]=row.case.original;
  const problems=new Map();
  if(!data.reviewer.trim())problems.set("reviewer","请填写审核人");
  if(!data.note.trim())problems.set("note","请填写观察到的事实和视角");
  const validFrame=n=>Number.isSafeInteger(n)&&n>=0&&Object.hasOwn(times,n);
  if(!validFrame(data.evidence_frame)||data.evidence_frame<first||data.evidence_frame>last)
    problems.set("proof",`请使用本拍 F${first} 至 F${last} 内的实际证据帧`);
  if(data.action==="correct"){
    for(const [key,label] of Object.entries({start:"开始",contact:"触球",end:"结束"})){
      if(!validFrame(data[key]))problems.set(key,`请填写有效的${label}帧`);
    }
    if([data.start,data.contact,data.end].every(validFrame)&&!(data.start<=data.contact&&data.contact<=data.end))
      problems.set("contact","触球帧应在开始帧与结束帧之间");
    if(data.contact===null)problems.set("contact","请填写触球帧，看不清可选「证据不足」");
  }
  reviewError([...problems.values()].join("。"),[...problems.keys()]);
  return !problems.size;
}
async function save(b){
  const v=id=>el(id).value, number=id=>v(id)===""?null:Number(v(id));
  const op=b.dataset.op||"feedback";
  const extra=op==="plan"?{conditions:v("conditions"),baseline_replay:el("use-replay")?.checked?v("use-replay"):null,
    replace_plan:!!current.items.find(r=>r.case.case===selected)?.training?.stale}:op==="retest"?{target:v("target"),practice_note:v("practice"),same_conditions:el("same").checked,follow_up:v("follow-up")}:
    {action:b.dataset.action,reviewer:v("reviewer"),note:v("note"),evidence_frame:number("proof"),stroke:v("stroke"),
     valid:el("valid").checked,start:number("start"),contact:number("contact"),end:number("end"),suggestion:v("suggestion")};
  if(op==="feedback"&&!validateReview(extra))return;
  if(op==="retest"){
    if(extra.follow_up==="adjust"){
      extra.adjustment=v("adjustment").trim();
      if(!extra.adjustment)return practiceMessage("请写下调整后的练习内容。",true);
    }
    extra.target_revision=current.practice?.ai_targets?.[selected]?.find(t=>t.session_id===extra.target)?.revision_id;
    if(!extra.target_revision||!extra.practice_note.trim()||!extra.same_conditions)
      return practiceMessage("请选择可比录像、填写实际练习记录，并确认喂球条件相同。",true);
  }
  b.disabled=true;
  const turn=++serial;
  const submitted=selected;
  const draft=el(op==="feedback"?"review-fields":"practice-plan");
  try{
    const data=await request(op,extra);
    draft?.clearDraft?.();
    if(turn!==serial)return;
    current=data;el("error").hidden=true;overview();showQueue();
    el("notice").textContent="已保存 · "+summary();
    if(op!=="feedback"&&submitted===selected)practiceMessage(op==="plan"?"已建立复测任务。":"复测已保存，学员成长已更新。");
    if(op==="feedback"&&el("review-saved")){
      const status=el("review-saved");
      status.textContent=`第 ${submitted} 拍已保存 · ${actionNames[extra.action]}`;
      status.hidden=false;
      const form=status.closest?.("details");
      if(form&&submitted===selected)form.open=true;
      status.scrollIntoView?.({block:"nearest"});
    }
  }
  finally{b.disabled=false;}
}
function summary(){
  if(current.media_kind==="clip")return "可按拍次回看片段，片段无法逐帧对齐。"+current.media_notice;
  if(current.media_kind==="recording")return current.media_notice;
  if(current.media_kind==="none")return "可继续查看动作记录或打开「原始分析快照」。";
  if(!current.items)return current.manual?"查看整段审核记录和已签署的教练意见。":"选择已有证据清单、已绑定机位的训练录像。";
  return [current.items.some(conflict)?"存疑拍保留人工修订，不生成练习。":"",current.camera_view].filter(Boolean).join(" ");
}
function fileMotionLink(across){
  const link=el("file-motion");
  if(!link)return;
  link.hidden=across||!sid()||current?.session_id!==sid()||!current?.file_motion_available;
  if(!link.hidden)link.href="/static/file_motion.html?session_id="+encodeURIComponent(sid());
}
function setView(name){
  if(name!=="review")hideReplay();
  const across=["growth","coach"].includes(name);
  fileMotionLink(across);
  el("motion-3d").hidden=across||!sid();
  el("motion-3d").href="/static/motion_3d.html?session_id="+encodeURIComponent(sid());
  el("session").hidden=el("session-label").hidden=el("editor-tab").hidden=el("snapshot-tab").hidden=across;
  for(const button of document.querySelectorAll("[data-view]"))button.setAttribute("aria-pressed",String(button.dataset.view===name));
  el("summary").hidden=across;
  el("coach-queue").hidden=name!=="coach";
  el("growth").hidden=name!=="growth";
  el("review").hidden=name!=="review";
  el("advanced").hidden=el("report").hidden=across||name==="review";
  video.pause();
  if(el("advanced").hidden){
    el("legacy").removeAttribute("src");
    if(name==="growth")showGrowth(sessions.find(s=>s.session_id===sid()));
    if(name==="coach")showCoachQueue();
    return;
  }
  editorContext(name);
  el("report").href=current.report+"?view="+name;
  el("legacy").src=el("report").href;
}
function editorContext(name){
  const activity=current.practice?.impact;
  const plans=activity?.ai_plans??(current.items||[]).filter(r=>r.training&&!r.training.stale).length;
  const signed=activity?.signed_plans??(current.practice?.plans||[]).filter(p=>!p.stale).length;
  const impact=(plans?"本场有 "+plans+" 项 AI 练习，提交后退出当前比较。":
    signed?"本场有 "+signed+" 项签分练习，重新发布会使原基线过期。":"")+
    (activity?.comparisons?"另有 "+activity.comparisons+" 条复测引用本场，版本变化后需重新核对。":"");
  el("context").textContent=name==="editor"?
    (current.source==="manual"?"已定稿。返回「本场复盘」即可在有签分的拍次安排练习。":
    "先查漏拍、重复拍，再逐帧确认触球，最后签署五维评分。首次提交后将暂停逐拍修订、重评及关联的 AI 复测。")+impact:
    "以下为录制结束时的原始诊断。帧号与数值保留初次分析结果，不会修改当前复核记录。";
}
async function updateOverview(event){
  if(event.origin!==location.origin||event.source!==el("legacy").contentWindow||
     event.data?.type!=="manual-review-update"||event.data.session_id!==sid()||el("advanced").hidden)return;
  const turn=serial;
  const data=await request("state");
  if(turn!==serial||el("advanced").hidden)return;
  current=data;
  overview();
  editorContext("editor");
}
document.defaultView?.addEventListener("message",event=>updateOverview(event).catch(fail));
function renderUsage(){
  const calls=current.calls||[];
  el("usage").textContent=calls.length?calls[0].model+" · 本场累计 "+calls.length+" 次调用 · 输入 "+calls.reduce((s,x)=>s+(x.input_tokens||0),0)+" / 输出 "+calls.reduce((s,x)=>s+(x.output_tokens||0),0)+" tokens · 仅供辅助复核":"";
}
function noVideo(message){
  stopReplay();
  el("drill-link").hidden=true;
  video.hidden=el("transport").hidden=true;
  el("media-error").hidden=false;
  el("media-error").textContent=message||"本场原片或源帧时间不可用，可在「原始分析快照」查看已有片段。";
}
async function load(reset=true,view="review"){
  const turn=++serial;clearTimeout(timer);el("error").hidden=true;
  hideReplay();
  if(reset){
    current=null;selected=null;el("overview").hidden=true;el("workspace").hidden=true;
    el("filter").value="all";el("interrupted").hidden=el("review-start").hidden=el("reassess-panel").hidden=true;
    el("notice").textContent="读取录像证据…";video.onerror=null;video.removeAttribute("src");times={};frames=[];
    setView("review");
  }
  if(["growth","coach"].includes(view)){el("overview").hidden=false;setView(view);return;}
  const data=await request("state");if(turn!==serial)return;
  current=data;
  fileMotionLink(false);
  const working=["queued","running"].includes(data.job.status);
  overview();
  if(["editor","snapshot"].includes(view)){setView(view);return;}
  const canReview=data.can_review===true;
  el("review-start").hidden=working||!!data.items||data.manual||!canReview;
  el("run").disabled=!canReview||!data.configured;
  el("reassess").disabled=!canReview||working||!data.configured;
  const retry=canReview&&["interrupted","failed"].includes(data.job.status)&&!data.manual;
  el("interrupted").hidden=!retry;
  if(retry){
    const stage=(data.job.last_stage||data.job.stage||"排队中").replace(/[a-z]+/g,k=>stages[k]||k);
    el("interrupted").textContent=`上次复核停在「${stage}」。本机保留 ${Number(data.job.saved||0)} 个已校验结果。重试时只复用请求完全相同的结果，其余请求可能再次计费。`;
  }
  el("run").textContent=retry?"核对并重试本场复核":"发送本场动作帧并开始复核";
  el("reassess").textContent=retry?"核对并重试修订重评":"按修订重新评估";
  el("notice").textContent=working?data.job.stage.replace(/[a-z]+/g,k=>stages[k]||k):
    data.manual_status==="draft"?"本场已有整段审核草稿，请在「整段核查与评分」继续。":
    canReview&&!data.configured&&(data.pending.length||!data.items&&!data.manual)?"本机未配置 OPENAI_API_KEY":summary();
  if(retry&&data.job.status==="failed")fail(Error(data.job.stage));
  if(working){
    el("workspace").hidden=true;
    timer=setTimeout(()=>load(false).catch(fail),1800);return;
  }
  const recording=data.media_kind==="recording";
  const query="?session_id="+encodeURIComponent(sid())+(recording?"&media=recording":"");
  times={};frames=[];video.onerror=null;
  if(data.has_media&&data.media_kind!=="clip"){
    try{
      if(recording)el("notice").textContent="正在核对直播录像和逐帧写入记录…";
      const timeline=await get("/api/astra/timeline"+query);
      if(turn!==serial)return;
      if(recording)el("notice").textContent=summary();
      times=timeline;frames=Object.keys(times).map(Number).sort((a,b)=>a-b);
      el("media-error").hidden=true;
      video.hidden=el("transport").hidden=false;
      video.onerror=()=>noVideo(recording?"本机无法播放这场直播录像，可在「原始分析快照」查看片段。":null);
      video.src="/api/astra/video"+query;
    }catch(e){
      if(turn!==serial)return;
      el("review-start").hidden=el("reassess-panel").hidden=true;
      if(recording&&data.clip_event_ids?.length){
        data.media_kind="clip";
        el("notice").textContent=e.message+"。"+summary();
      }else{
        el("notice").textContent="请核对本场录像和逐帧记录，或在「原始分析快照」查看已有片段。";
        noVideo(e.message);
      }
    }
  }else noVideo(data.media_notice);
  const params=new URLSearchParams(location.search);
  if(!selected)selected=requestedCase(params);
  const filter=params.get("filter");
  if(reset&&data.items&&filter&&[...el("filter").options].some(o=>o.value===filter)&&
      data.items.some(r=>matchesQueue(r,filter)))el("filter").value=filter;
  el("workspace").hidden=false;
  renderUsage();
  showQueue();
  if(location.hash==="#practice-plan")el("practice-plan")?.scrollIntoView({block:"center"});
}
function studentGroups(rows){
  const groups=new Map();
  for(const s of rows){
    if(!groups.has(s.player_id))groups.set(s.player_id,`${s.player_id==="default"?"待归属":s.player_name} · ${s.growth_recordings} 段`);
  }
  return [...groups];
}
function studentSessions(player,wanted){
  const rows=sessions.filter(s=>s.player_id===player);
  if(!rows.length)el("student").selectedIndex=-1;
  showStudentAvatar(el("student-avatar"),rows[0]);
  el("student-trigger").disabled=!sessions.length;
  el("student-name").textContent=el("student").selectedOptions?.[0]?.textContent||"选择学员";
  el("session").innerHTML=options(Object.fromEntries(rows.map(s=>[s.session_id,sessionLabel(s)])),wanted);
}
let initSerial=0;
initStudentPicker(()=>sessions,"student","reload");
async function init(){
  const turn=++initSerial;
  const [config,rows]=await Promise.all([get("/api/config"),get("/api/sessions")]);
  if(turn!==initSerial)return;
  sessions=rows.sort((a,b)=>trainingTime(b)-trainingTime(a));token=config.token;
  const query=new URLSearchParams(location.search);
  const player=query.get("player_id");
  const wanted=query.get("session_id")||rows.find(s=>s.player_id===player)?.session_id||sid();
  const owner=player||rows.find(s=>s.session_id===wanted)?.player_id||
    (query.get("view")==="growth"&&rows.find(s=>s.player_id!=="default")?.player_id)||rows[0]?.player_id;
  el("student").innerHTML=options(Object.fromEntries(studentGroups(rows)),owner);
  studentSessions(owner,wanted);
  if(!rows.length){el("notice").textContent="暂无录像，请先在控制台分析本地录像。";return;}
  if(player&&!rows.some(s=>s.session_id===wanted&&s.player_id===player)){
    el("session").selectedIndex=-1;
    el("overview").hidden=el("workspace").hidden=true;
    throw Error("该学员暂无可用场次，请选择已绑定的录像。");
  }
  if(wanted&&!rows.some(s=>s.session_id===wanted)){
    el("session").selectedIndex=-1;
    throw Error("未找到对应场次，请选择其他录像。");
  }
  await load(true,query.get("view"));
}
el("filter").onchange=()=>{if(current?.items)showQueue();};
el("student").onchange=()=>{
  studentSessions(el("student").value);
  el("session").onchange();
};
el("session").onchange=()=>{
  ++initSerial;
  const view=!el("growth").hidden?"growth":!el("coach-queue").hidden?"coach":"review";
  history.replaceState(null,"","?session_id="+encodeURIComponent(sid())+(view==="growth"?"&view=growth":view==="coach"?"&view=coach&scope=student":""));
  load(true,view).catch(fail);
};
el("reload").onclick=()=>init().catch(fail);
for(const button of el("overview").querySelectorAll("[data-view]")){
  button.onclick=()=>{
    if(button.getAttribute("aria-pressed")==="true")return;
    const view=button.dataset.view;
    const url=new URL(location.href);
    url.searchParams.delete("player_id");
    url.searchParams.set("session_id",sid());
    if(view!=="review")url.searchParams.set("view",view);
    else url.searchParams.delete("view");
    if(view!=="coach")url.searchParams.delete("scope");
    url.hash="";
    history.replaceState(null,"",url);
    if(view==="review")load().catch(fail);
    else {++serial;clearTimeout(timer);setView(view);}
  };
}
async function launch(operation,b){
  if(!current?.can_review)return;
  const retry=["failed","interrupted"].includes(current.job?.status);
  if(retry&&!confirm(`将对${operation==="reassess"?"待重评的 "+current.pending.length+" 拍":"本场未完成的复核"}重试。已校验且请求相同的结果会复用。其余裁剪帧和数值将发送至 OpenAI，可能重复计费。继续吗？`))return;
  b.disabled=true;
  const turn=++serial;
  try{
    await request(operation,{send_frames:true,confirm_retry:retry});
    if(turn===serial)await load(false);
  }catch(e){if(turn===serial){fail(e);b.disabled=false;}}
}
el("run").onclick=()=>launch("start",el("run"));
el("reassess").onclick=()=>launch("reassess",el("reassess"));
init().catch(fail);
