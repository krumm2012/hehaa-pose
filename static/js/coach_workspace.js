"use strict";

// Summaries contain no editable grades. A link always opens the underlying recording.
const coachKinds={
  required:["review","必须复核","核对动作和触球证据","逐拍核对"],
  conflict:["review","重评存疑","保留人工帧号，重新核对评语依据","看存疑拍"],
  pending:["review","待重评","人工修订已锁定，旧建议暂停使用","查看修订"],
  job:["review","复核进度","查看本场处理状态","查看进度"],
  editor:["sign","整段草稿","继续核查漏拍、触球与教练评分","继续核查"],
  rebuild:["practice","基线有变化","原练习已保留，请核对新基线","核对基线"],
  practice:["practice","练习与复测","","查看任务"],
  signed_missing:["sign","待核对签分","","查看定稿"],
  recommended:["review","建议复核","查看与初次检测不同的判断","看建议"],
  sample:["review","抽查","核对自动完成的拍次","抽查动作"],
  raw:["start","原始检测","尚未逐拍复核，可先查看动作记录","打开复盘"]
};
const jobLabels={running:"复核中",queued:"已排队",interrupted:"上次中断",failed:"复核失败"};
let coachRequest=0;
function coverageMarkup(data){
  const labels={assisted:"模型辅助复核",declared_blind:"声明为盲标，独立性未核验",unspecified:"标注方式未记录"};
  const n=data.groups.reduce((sum,g)=>sum+g.recordings,0);
  const skipped={identity:"原片变化或重复归属",fixture:"测试样本",unverified:"核验未通过"};
  const reasons=Object.entries(data.skip_reasons||{}).map(([k,n])=>(skipped[k]||"其他")+" "+Number(n)).join(" · ");
  const groups=data.groups.map(g=>`<h3>${g.legacy?"旧版存档 · ":""}${labels[g.method]} · ${g.recordings} 份定稿</h3>
    ${g.legacy?`<p class="review-help">已复现原有动作配对。旧版缺少完整校验信息，只统计记录，不计算触球时差。${g.unidentified?Number(g.unidentified)+" 份缺少原片摘要，可能重复。":""}</p>`:""}
    <p>人工有效 ${countBy(g.rows,"reference")} 拍 · 已确认触球 ${countBy(g.rows,"confirmed")} 拍 · 待核对 ${g.rows.reduce((n,r)=>n+(r.unreviewed||0),0)} 拍 · 存疑 ${countBy(g.rows,"uncertain")} 拍</p>
    <div class="coverage-scroll" tabindex="0" role="region" aria-label="动作对照数据">
    <table><thead><tr><th>动作</th><th>原始候选</th><th>人工有效</th><th>漏检</th><th>多检</th><th>类型不符</th><th>类型未定</th><th>待核触球</th><th>触球存疑</th><th>可计时 / 已确认</th><th>触球平均绝对时差</th></tr></thead>
    <tbody>${g.rows.map(r=>`<tr><th scope="row">${side[r.stroke]||"不明确"}</th>
      <td>${r.predicted}</td><td>${r.reference}</td><td>${r.missed}</td><td>${r.extra}</td><td>${r.different}</td>
      <td>${r.unresolved??"—"}</td><td>${r.unreviewed??"—"}</td>
      <td>${r.reference?r.uncertain+" / "+r.reference:"—"}</td><td>${r.confirmed?r.timed+" / "+r.confirmed:"—"}</td>
      <td>${Number.isFinite(r.mean_error_ms)?r.mean_error_ms+" ms":"—"}</td></tr>`).join("")}</tbody></table></div>
    <small>人工另排除 ${g.excluded} 条。漏检按人工动作归类，多检按原始预测归类。已配对但有一方未明确动作，计入「类型未定」。</small>`).join("");
  return `<p>已核对 ${n} 份定稿 · 未整段定稿 ${data.pending} 段 · 跳过 ${data.skipped} 段${reasons?"（"+reasons+"）":""}</p>
    ${groups||'<p>还没有可用的整段定稿。先核查完整录像，标出漏拍、多余拍和看不清的触球。</p>'}
    <p class="muted">只对照原始检测与人工定稿。触球时差只统计人工确认且两端都有可靠原片时间的匹配拍次。— 表示没有可用样本。独立准确率尚未验证。</p>`;
}
function taskLink(task){
  const pos=task.positions[0];
  let url=reviewUrl(task.session_id,pos)+"&player_id="+encodeURIComponent(task.player_id);
  if(task.kind==="editor"||task.kind==="signed_missing"&&(task.contacts||task.grades))url+="&view=editor";
  if(["required","recommended","pending","sample","conflict"].includes(task.kind))url+="&filter="+task.kind;
  if(["practice","rebuild"].includes(task.kind))url+="#practice-plan";
  return url;
}
function taskLine(task,owner){
  const [group,title,hint,action]=coachKinds[task.kind];
  const signing=task.kind==="signed_missing"&&(task.contacts||task.grades);
  const status=signing?"整段核查与评分":task.kind==="job"?jobLabels[task.job]:title;
  const count=task.positions.length;
  const label=task.kind==="practice"?`${task.source==="manual"?"教练签分":"AI 暂评"} · ${side[task.stroke]||"动作"} · ${dimensions[task.focus]}`:status;
  const sub=task.kind==="practice"?task.drill:task.reason||hint;
  const next=signing?[task.contacts&&`待核触球 ${Number(task.contacts)} 拍`,task.grades&&`待补评分 ${Number(task.grades)} 拍`].filter(Boolean).join(" · "):
    task.kind==="practice"?(task.ready?`${Number(task.ready)} 段可复测`:"等待后续录像"):
    count?task.positions.slice(0,4).map(n=>"第 "+Number(n)+" 拍").join("、")+(count>4?" 等":""):"整场";
  const tone=["required","conflict"].includes(task.kind)||task.job==="interrupted"?"required":group==="practice"?"":"recommended";
  return `<article class="task-line">
    <div class="task-owner"><span class="student-avatar" data-owner="${escapeText(task.player_id)}"></span>
      <div><b>${escapeText(owner.player_id==="default"?"待归属":owner.player_name)}</b>
      <small>${dateText(task.timestamp)} · ${timeBasis(owner)}</small></div></div>
    <div><b>${escapeText(label)}</b><small>${escapeText(sub)}</small></div>
    <span class="tag ${tone}">${next}</span>
    <a href="${escapeText(taskLink(task))}">${signing?(task.contacts?"核对触球":"查看评分"):task.kind==="practice"&&task.ready?"记录复测":action} →</a></article>`;
}
async function showCoachQueue(){
  const turn=++coachRequest, panel=el("coach-queue");
  const selectedPlayer=el("student").value;
  const query=new URLSearchParams(location.search);
  let scope=query.get("scope")==="student"?"student":"all";
  let category="all";
  panel.textContent="正在核对有效版本与复测任务…";
  try{
    const data=await request("coach_queue");
    if(turn!==coachRequest||panel.hidden)return;
    const owners=new Map(sessions.map(s=>[s.session_id,s]));
    const order=Object.keys(coachKinds);
    const tasks=data.tasks.filter(t=>owners.get(t.session_id)?.player_id===t.player_id&&Object.hasOwn(coachKinds,t.kind))
      .sort((a,b)=>order.indexOf(a.kind)-order.indexOf(b.kind)||b.timestamp-a.timestamp);
    function render(){
      const scoped=tasks.filter(t=>scope==="all"||t.player_id===selectedPlayer);
      const groups={all:"全部",review:"逐拍复核",practice:"练习与复测",sign:"整段核查",start:"未复盘"};
      const matching=key=>scoped.filter(t=>key==="all"||coachKinds[t.kind][0]===key);
      const shown=matching(category);
      const ready=scoped.filter(t=>t.kind==="practice"&&t.ready).length;
      const count=new Set(scoped.map(t=>t.session_id)).size;
      panel.innerHTML=`<div class="growth-title"><div><h2>教练待办</h2>
          <small>${count} 段录像有待办 · ${ready} 项练习可复测 · 同一原片只列当前版本</small></div>
          <div class="coach-scope">${[["all","全部学员"],["student","当前学员"]].map(([key,label])=>
          `<button type="button" data-scope="${key}" aria-pressed="${scope===key}">${label}</button>`).join("")}</div></div>
        <div class="task-filters flex">${Object.entries(groups).map(([key,label])=>
          `<button type="button" data-category="${key}" aria-pressed="${category===key}">${label} <b>${matching(key).length}</b></button>`).join("")}</div>
        <div class="growth-list">${shown.map(t=>taskLine(t,owners.get(t.session_id))).join("")||
          '<p class="empty-list">当前范围没有这类待办。</p>'}</div>
        <small>每项待办可包含多拍。查看不会启动云端复核，也不会更改签分。</small>
        <details class="reference-coverage block"><summary>按动作核对检测与人工定稿 · ${scope==="all"?"全部学员":"当前学员"}</summary>
          <div role="status"></div></details>`;
      const reference=panel.querySelector(".reference-coverage");
      reference.ontoggle=async()=>{
        if(!reference.open||reference.dataset.loaded)return;
        const body=reference.querySelector("[role=status]");
        reference.dataset.loaded="1";
        body.textContent="正在本机核对定稿与原片时间…";
        try{
          const data=await request("reference_coverage",scope==="student"?{player_id:selectedPlayer}:{});
          if(reference.isConnected&&turn===coachRequest)body.innerHTML=coverageMarkup(data);
        }catch(error){
          delete reference.dataset.loaded;
          body.textContent=error.message+" 收起后重新展开可重试。";
        }
      };
      for(const node of panel.querySelectorAll("[data-owner]"))showStudentAvatar(node,sessions.find(s=>s.player_id===node.dataset.owner));
      for(const b of panel.querySelectorAll("[data-category]"))b.onclick=()=>{category=b.dataset.category;render();};
      for(const b of panel.querySelectorAll("[data-scope]"))b.onclick=()=>{
        scope=b.dataset.scope;
        const url=new URL(location.href);url.searchParams.set("scope",scope);
        history.replaceState(null,"",url);render();
      };
    }
    render();
  }catch(e){if(turn===coachRequest&&!panel.hidden)panel.textContent="待办加载失败，请刷新。"+e.message;}
}

function targetFields(targets,mode){
  const usable=targets.filter(t=>!t.reason), unavailable=targets.filter(t=>t.reason);
  const label=t=>{
    const row=sessions.find(s=>s.session_id===t.session_id);
    return row?dateText(trainingTime(row))+" · "+timeBasis(row):"新录像";
  };
  const choices=usable.map(t=>`<option value="${escapeText(t.session_id)}">${escapeText(label(t))} · ${Number(t.count)} 拍 · 中位 ${Number(t.median)} 分</option>`).join("");
  const excluded=unavailable.length?`<details class="exclusions"><summary>暂不可比的录像 · ${unavailable.length}</summary>
    ${unavailable.map(t=>`<p><a href="${reviewUrl(t.session_id)}" target="_blank" rel="noopener">${escapeText(label(t))} ↗</a> · ${escapeText(t.reason)}</p>`).join("")}</details>`:"";
  const field=(name,legacy)=>mode==="ai"?'id="'+legacy+'"':'name="'+name+'"';
  return `${usable.length?`<div class="plan-fields">
    <label>后续录像<select required ${field("target","target")}><option value="">选择同条件的录像</option>${choices}</select></label>
    <button type="button" data-pair="" hidden>对照两场动作</button>
    <label>实际练习记录<textarea rows="2" required maxlength="500" ${field("practice_note","practice")} placeholder="记录练习量、观察结果和需要调整的内容"></textarea></label>
    <label>下一步安排<select ${field("follow_up","follow-up")}>${options(followUp,"pending")}</select></label>
    <label class="adjust-drill" hidden>调整后的练习内容<textarea rows="2" maxlength="500" disabled ${field("adjustment","adjustment")} placeholder="沿用训练重点和复测标准，写下新的练习方式"></textarea></label>
    <label class="consent"><input type="checkbox" required ${field("same_conditions","same")}> 已核对两场喂球条件相同</label>
    <button class="primary" ${mode==="ai"?'type="button" data-op="retest"':'type="submit"'}>保存复测对比</button></div>`:
    '<p class="muted">暂无可比较的后续录像。<a href="/">添加下一场录像 →</a></p>'}${excluded}`;
}

function wireAdjustment(select, field){
  if(!select||!field)return;
  select.onchange=()=>{
    const adjust=select.value==="adjust";
    field.closest("label").hidden=!adjust;
    field.disabled=!adjust;
    field.required=adjust;
  };
}

function signedPlanCard(plan){
  const done=["complete","closed","stale"].includes(plan.status);
  const name=({planned:"待复测",closed:"已停止",stale:"基线已过期",complete:"已完成"})[plan.status]||followUp[plan.status];
  const key=escapeText(plan.plan_id);
  return `<article class="signed-card" data-plan="${key}">
    <div class="bar-head"><b>${dimensions[plan.focus]} · ${side[plan.stroke]}</b><span class="tag ${plan.stale?"required":""}">${name}</span></div>
    <p class="callout">${escapeText(plan.drill)}</p>
    ${plan.original_drill&&plan.original_drill!==plan.drill?`<small>初始练习　${escapeText(plan.original_drill)}</small>`:""}
    <p>复测标准　${escapeText(plan.goal)}<br>喂球条件　${escapeText(plan.conditions)}</p>
    ${plan.stale?'<small>原任务保留在历史中。新基线只使用当前签分，旧复测不带入。</small>':
      `<p class="baseline">签分基线　${plan.before} / 5 · ${plan.baseline.length} 拍</p>
       ${plan.results.map(result=>result.stale?'<small>一条复测记录已过期，未计入成长。</small>':
        `<div class="retest-outcome"><a href="${reviewUrl(result.target,result.target_position)}" target="_blank" rel="noopener">查看复测录像 ↗</a>
        <b>${plan.before} → ${result.after} / 5</b><small>${plan.baseline.length} 拍 → ${result.n_after} 拍 · ${followUp[result.follow_up]}</small>
        <button type="button" data-pair="${escapeText(result.target)}">对照两场动作</button>
        <p>${escapeText(result.practice_note)}</p>
        ${result.adjustment?`<p>调整为　${escapeText(result.adjustment)}</p>`:""}</div>`).join("")}` }
    ${plan.close_note?`<small>停止原因　${escapeText(plan.close_note)}</small>`:""}
    ${plan.restart?`<button type="button" data-reuse="${key}">沿用原练习文字</button>`:""}
    ${done?"":`<form data-practice="signed_retest" data-plan="${key}">${targetFields(plan.targets,"manual")}</form>`}
    ${done&&!plan.restart?"":`<details><summary>停止跟踪这项练习</summary>
      <form class="plan-fields" data-practice="signed_close" data-plan="${key}">
      <label>停止原因<input name="practice_note" required maxlength="500"></label><button>确认停止并保留记录</button></form></details>`}
  </article>`;
}

function signedView(event){
  const book=current.practice;
  if(!book||current.source!=="manual")return "";
  const hit=book.signed.find(h=>h.event_id===event.event_id);
  const plans=book.plans.filter(p=>!p.stale&&p.stroke===event.stroke_type);
  const restart=book.plans.filter(p=>p.restart?.event_id===event.event_id&&p.stroke===event.stroke_type);
  const past=book.plans.filter(p=>p.stale&&!p.restart);
  const group=book.signed.filter(h=>h.stroke===event.stroke_type);
  const open=new Set(plans.filter(p=>!["complete","closed"].includes(p.status)).map(p=>p.focus));
  const available=Object.fromEntries(Object.entries(dimensions).filter(([key])=>!open.has(key)));
  const previous=book.previous_drills?.[event.source_event_id];
  const canReuse=previous&&previous.stroke===event.stroke_type&&available[previous.focus]&&
    !restart.some(p=>p.focus===previous.focus);
  const scores=hit?`<div class="signed-grades">${Object.entries(dimensions).map(([k,label])=>
    `<small>${label}<b>${hit.ratings[k]} / 5</b></small>`).join("")}</div>`:"";
  return `<section class="block signed-view" id="practice-plan" tabindex="-1">
    <div class="bar-head"><h3>教练练习与复测</h3><span class="tag">签署版</span></div>
    ${scores}
    <p class="muted">${escapeText(book.reason||(!hit?"本拍缺少可用的正式签分，请在整段核查中确认。":
      `上方是本拍签分。复测取本场同动作 ${group.length} 拍的单项中位分，与 AI 暂评分开统计。`))}</p>
    ${book.legacy?'<p class="review-help">旧版机位资料仅能与相同旧版标定比较。</p>':""}
    ${plans.map(signedPlanCard).join("")}
    ${restart.map(signedPlanCard).join("")}
    ${!book.reason&&hit&&Object.keys(available).length?`<details ${!plans.length||restart.length?"open":""}><summary>${plans.length?"再安排一项练习":"按本场签分建立练习"}</summary>
      <form class="plan-fields" data-practice="signed_plan">
        ${canReuse?`<div class="prior-drill"><small>同一拍原练习 · ${escapeText(previous.drill)}</small>
          <button type="button" data-reuse>沿用原练习文字</button>
          <small>只带入维度、练习、标准和喂球条件。请核对后再确认签分基线。</small></div>`:""}
        <label>训练重点<select name="focus" required><option value="">选择一个评分维度</option>${options(available)}</select></label>
        <label>练习内容<textarea name="drill" maxlength="500" required rows="2" placeholder="教练指定练习，例如定点喂球后回到准备位"></textarea></label>
        <label>复测标准<input name="goal" maxlength="500" required placeholder="下次从相同视角观察什么"></label>
        <label>喂球条件<input name="conditions" maxlength="500" required placeholder="例如定点正手、中速、腰部高度"></label>
        <button class="primary">确认签分基线并建立练习</button>
      </form></details>`:""}
    ${past.length?`<details><summary>历史任务 · ${past.length}</summary>${past.map(signedPlanCard).join("")}</details>`:""}
    <p role="status" class="plan-message" hidden></p>
  </section>`;
}

function wirePractice(event){
  const panel=el("practice-plan");
  if(!panel||!current.practice)return;
  for(const form of panel.querySelectorAll("form[data-practice]")){
    const fields=form.elements;
    const plan=current.practice.plans.find(p=>p.plan_id===form.dataset.plan);
    keepDraft(form,form.dataset.practice+":"+(form.dataset.plan||""),current.practice.binding+":"+(plan?.seq||0));
    const sources=form.dataset.practice==="signed_plan"?panel.querySelectorAll("[data-reuse]"):[];
    for(const reuse of sources)reuse.onclick=()=>{
      const data=reuse.dataset.reuse?current.practice.plans.find(p=>p.plan_id===reuse.dataset.reuse):
        current.practice.previous_drills[event.source_event_id];
      const values={focus:data.focus,drill:data.drill,goal:data.goal||data.check,conditions:data.conditions};
      if(Object.keys(values).some(k=>fields.namedItem(k).value)&&
         !window.confirm("将替换当前表单里的练习文字，已保存的记录不受影响。继续？"))return;
      for(const [key,value] of Object.entries(values))fields.namedItem(key).value=value;
      fields.namedItem("drill").dispatchEvent(new Event("input"));
      form.closest("details").open=true;
      fields.namedItem("drill").focus();
    };
    const target=fields.namedItem("target");
    wireAdjustment(fields.namedItem("follow_up"),fields.namedItem("adjustment"));
    if(target)target.onchange=()=>{
      fields.namedItem("same_conditions").checked=false;
      form.querySelector("[data-pair]").hidden=!target.value;
    };
    form.onsubmit=async e=>{
      e.preventDefault();
      const btn=form.querySelector("button:not([type=button])"), op=form.dataset.practice;
      const extra=Object.fromEntries(new FormData(form));
      extra.binding=current.practice.binding;
      extra.event_id=event.event_id;
      if(plan){extra.seq=plan.seq;extra.plan_id=plan.plan_id;}
      if(target){
        extra.same_conditions=fields.namedItem("same_conditions").checked;
        extra.target_binding=plan.targets.find(t=>t.session_id===target.value)?.binding;
      }
      const turn=++serial, previous=selected;
      btn.disabled=true;
      try{
        const next=await request(op,extra);
        form.clearDraft?.();
        if(turn!==serial)return;
        current=next;
        overview();showQueue();
        if(previous===selected){
          const message=el("practice-plan")?.querySelector(".plan-message");
          if(message){
            message.hidden=false;
            message.textContent=({signed_plan:"已建立签分练习，可在教练待办中跟踪。",signed_close:"已停止跟踪，历史记录已保留。",signed_retest:"已保存复测，学员成长已更新。"})[op];
            message.scrollIntoView({block:"nearest"});
          }
        }
      }catch(error){
        if(turn!==serial||!form.isConnected)return;
        const message=panel.querySelector(".plan-message");
        message.hidden=false;message.textContent=error.message;
        message.setAttribute("role","alert");message.scrollIntoView({block:"nearest"});
      }finally{btn.disabled=false;}
    };
  }
}

// Drafts stay in this tab and are never treated as signed decisions or consent.
function keepDraft(container,kind,version){
  if(!container?.querySelectorAll||typeof window==="undefined")return;
  const fields=[...container.querySelectorAll("input,select,textarea")].filter(field=>
    (field.name||field.id)&&(field.type!=="checkbox"||field.id==="valid")&&
    !["target","follow-up","follow_up"].includes(field.name||field.id));
  if(!fields.length)return;
  const key="tennis.review.draft.v1:"+JSON.stringify([el("student").value,sid(),selected,kind]);
  const note=document.createElement("small");
  note.className="draft-state";
  note.hidden=true;
  const readValue=field=>field.type==="checkbox"?field.checked:field.value;
  const initial=fields.map(readValue);
  const read=()=>{
    try{return JSON.parse(window.sessionStorage.getItem(key)||"null");}
    catch{return null;}
  };
  const clear=()=>{
    try{window.sessionStorage.removeItem(key);}catch{}
    note.hidden=true;
  };
  const values=()=>Object.fromEntries(fields.map(field=>[field.name||field.id,readValue(field)]));
  const save=()=>{
    if(fields.every((field,i)=>readValue(field)===initial[i])){clear();return;}
    try{
      window.sessionStorage.setItem(key,JSON.stringify({version,fields:values()}));
      note.textContent="未提交，已暂存在此标签页。";
    }catch{note.textContent="此浏览器无法暂存草稿，切换前请先保存。";}
    note.hidden=false;
  };
  const saved=read();
  if(saved?.fields){
    if(saved.version===version){
      for(const field of fields){
        const value=saved.fields[field.name||field.id];
        if(field.type==="checkbox"&&typeof value==="boolean")field.checked=value;
        else if(typeof value==="string"&&(field.tagName!=="SELECT"||[...field.options].some(o=>o.value===value)))field.value=value;
      }
      const details=container.closest("details");
      if(details)details.open=true;
      note.textContent="已恢复此标签页未提交的草稿。请重新核对勾选项和提交范围。";
      note.hidden=false;
    }else{
      const prior=document.createElement("details"), heading=document.createElement("summary"), text=document.createElement("p");
      heading.textContent="版本已变化，查看旧草稿（未自动填入）";
      text.textContent=fields.map(field=>[field.labels?.[0]?.firstChild?.textContent||field.name||field.id,
        saved.fields[field.name||field.id]]).filter(([,v])=>typeof v==="boolean"||typeof v==="string"&&v)
        .map(([k,v])=>k+"　"+(typeof v==="boolean"?(v?"纳入":"排除"):v)).join("\n");
      prior.className="prior-draft";prior.append(heading,text);container.prepend(prior);
    }
  }
  container.append(note);
  for(const field of fields)field.addEventListener("input",save);
  container.clearDraft=clear;
}
