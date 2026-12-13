"use strict";
// Same-origin, student-scoped reads. Fetch per-swing history only when expanded.
const versionLabel={raw:"原始检测",astra:"Astra 初评",correction:"人工复核",reassessment:"修订后重评",
  manual:"整段定稿",draft:"整段草稿",practice:"练习与复测",replay:"独立重跑对照"};
const dateText=ts=>new Date(ts*1000).toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",year:"numeric",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false,timeZone:"Asia/Shanghai"});
const reviewUrl=(session,position)=>"/astra?session_id="+encodeURIComponent(session)+(position?"&case="+Number(position):"");
const growthApi=(pid,session)=>"/api/players/growth?player_id="+encodeURIComponent(pid)+(session?"&session_id="+encodeURIComponent(session):"");
const countBy=(rows,key)=>rows.reduce((n,r)=>n+r[key],0);

function versionMarkup(v){
  const rows=v.swings.map(m=>{
    const grades=Object.entries(m.ratings||{}).filter(([,value])=>Number.isFinite(value));
    const status=m.status==="supported"?"质检支持":m.status==="uncertain"?"证据存疑":
      m.status==="pending"?"待重评":actionNames[m.action]||"";
    const info=[status,Number.isInteger(m.evidence)?"证据 F"+m.evidence:"",
      Number.isFinite(m.signed)?"已签署 "+m.signed+" 分":""].filter(Boolean);
    return `<div class="history-move"><b>第 ${Number(m.position)} 拍 · ${side[m.stroke]||"未知"}</b>
      <span>${m.included?formatFrames(m.frames):"未纳入"}</span>
      <span>${info.join(" · ")}</span>
      ${grades.length?`<small>暂评　${grades.map(([k,n])=>dimensions[k]+" "+n).join("　")}</small>`:""}
      ${m.reason?`<small>${escapeText(m.reason)}</small>`:""}
      ${m.drill?`<small>练习　${escapeText(m.drill)}</small>`:""}</div>`;
  });
  const title=versionLabel[v.kind]||"历史版本";
  return `<details class="version" ${v.kind==="replay"?"open":""}><summary>
    ${title} ${v.active?'<span class="tag">当前采用</span>':""}
    <small>${dateText(v.recorded_at)}</small></summary>
    ${v.kind==="replay"?"<small>同一录像重新分析，仅供对照，不计为复测。</small>":""}
    ${rows.join("")||`<small>保存标注 ${Number(v.annotations)} 条</small>`}
    <small class="trace">版本 ${escapeText(v.version_id)} · 机位 ${escapeText(v.geometry?.slice(0,12)||"未记录")}</small></details>`;
}

function rowMarkup(row,max){
  const types=Object.entries(row.strokes).map(([key,n])=>`${side[key]||"其他"} ${Number(n)}`).join(" · ");
  const focus=[...new Set(row.drills.map(d=>dimensions[d.focus]))].join("、");
  const note=row.draft?"整段核查中":row.kind==="manual"?"整段已定稿":row.reviewed?`逐拍已处理 ${row.reviewed} 拍`:versionLabel[row.kind];
  const action=row.drills[0];
  return `<article class="growth-entry">
    <div class="growth-row"><div><b>${dateText(row.training_timestamp||row.first_seen)}</b>
      <small>${row.recorded_at?timeBasis(row):"首次分析时间 · 未读到 OSD"}</small>
      <small>${row.runs.length>1?row.runs.length+" 次分析 · 已合并":row.kind==="manual"?"已核对动作与边界":note}</small></div>
    <div><div class="bar-head"><b>${row.count} 拍</b><small>${types||"未检测到挥拍"}</small></div>
      <div class="track"><div style="width:${100*row.count/max}%"></div></div></div>
    <div><strong>${focus|| (row.kind==="raw"?"待复核":note)}</strong>
      <small>${row.signed?"正式评分 "+row.signed+" 拍":focus?(action.planned?"已安排复测":"可建立复测"):"暂无签署评分"}</small></div>
    <a href="${reviewUrl(row.session_id,action?.position)}">${action?"回看第 "+action.position+" 拍":"查看复盘"} ↗</a></div>
    ${row.retests.map(t=>`<div class="retest-outcome">
      <span class="tag">${t.source==="manual"?"教练签分":"AI 暂评"}</span> ${side[t.stroke]||"动作"} · ${dimensions[t.focus]}
      <b>中位分 ${t.before} → ${t.after} / 5</b><small>${t.n_before} 拍 → ${t.n_after} 拍 · ${followUp[t.follow_up]}</small>
      <div class="comparison-links">
        <button type="button" data-origin="${escapeText(row.session_id)}" data-pair="${escapeText(t.target)}"
          data-position="${Number(t.position)}" data-revision="${escapeText(row.version_id)}"
          data-plan="${escapeText(t.plan_id)}" data-binding="${escapeText(t.binding)}">双场对照</button>
        <a href="${reviewUrl(row.session_id,t.position)}#practice-plan">基线练习 ↗</a>
        <a href="${reviewUrl(t.target,t.target_position)}">复测录像 ↗</a></div>
      ${t.target_timestamp?`<small class="target-date">复测录像　${dateText(t.target_timestamp)} · ${timeBasis({time_basis:t.target_time_basis})||"分析时间"}</small>`:""}
      <p>${escapeText(t.note)}</p>${t.adjustment?`<p>调整为　${escapeText(t.adjustment)}</p>`:""}</div>`).join("")}
    <details class="runs"><summary>查看 ${countBy(row.runs,"versions")} 个版本</summary>
      ${row.runs.map(r=>`<div class="run" data-run="${escapeText(r.session_id)}" data-analyzed="${Number(r.timestamp)}"></div>`).join("")}
    </details></article>`;
}

function renderGrowth(data){
  const rows=data.sessions, retests=rows.flatMap(r=>r.retests);
  const focusRow=rows.find(r=>r.drills.some(d=>d.planned))||rows.find(r=>r.drills.length);
  const drill=focusRow?.drills.find(d=>d.planned)||focusRow?.drills[0];
  const signed=retests.filter(t=>t.source==="manual").length;
  const max=Math.max(1,...rows.map(r=>r.count));
  const comparison="/player-compare?player_id="+encodeURIComponent(data.player_id);
  return `<div class="growth-title">
    <div class="growth-identity"><span id="growth-avatar" class="student-avatar" aria-hidden="true"></span>
      <div><h2>${escapeText(data.player_name)} · 成长记录</h2><small>学员 ID　${escapeText(data.player_id)}</small></div>
    </div><a href="${comparison}">详细指标与历史管理 ↗</a></div>
    <div class="stats">${[["训练录像",rows.length+" 段",data.analyses+" 次分析，按原片去重"],
       ["记录挥拍",countBy(rows,"count")+" 拍","含待复核候选"],["人工签署评分",countBy(rows,"signed")+" 拍","与 AI 暂评分开"],
       ["同条件复测",retests.length+" 次",retests.length?`签分 ${signed} 次 · AI 暂评 ${retests.length-signed} 次`:"尚无可比记录"]].map(([label,value,hint])=>
         `<div><small>${label}</small><strong>${value}</strong><small>${hint}</small></div>`).join("")}</div>
    ${data.unindexed||data.failed?`<p class="review-help">待同步 ${data.unindexed} 场，分析失败 ${data.failed} 场，均未计入。</p>`:""}
    ${drill?`<section class="focus-card"><div><small>${drill.source==="manual"?"教练签分":"AI 暂评"} · ${drill.planned?"跟踪中":"可用练习"}</small><h3>${dimensions[drill.focus]}</h3></div>
       <div><p>${escapeText(drill.drill)}</p><small>复测标准　${escapeText(drill.check)}</small></div>
       <a href="${reviewUrl(focusRow.session_id,drill.position)}#practice-plan">${drill.planned?"查看任务":"安排复测"} →</a></section>`:""}
    <div class="growth-title"><h3>训练时间线</h3><small>按训练时间倒序 · 优先采用画面 OSD（北京时间）</small>
      <a href="/astra?view=coach&scope=student&player_id=${encodeURIComponent(data.player_id)}">本学员待办 →</a></div>
    <section class="growth-list">${rows.map(r=>rowMarkup(r,max)).join("")||"<p>暂无训练记录</p>"}</section>
    <p class="muted">重复分析保留在版本记录里。仅比较同学员、同标定、同动作、同维度且喂球条件相同的不同录像。签分和 AI 暂评分开统计，分数变化不能单独证明训练效果。</p>`;
}

function updateAvatar(student, avatar){
  for(const row of sessions)if(row.player_id===student.player_id)row.avatar=avatar;
  if(el("student").value!==student.player_id)return;
  showStudentAvatar(el("student-avatar"),student);
  showStudentAvatar(el("growth-avatar"),student);
}

function ownershipTools(panel,player){
  const rows=sessions.filter(s=>s.player_id===player);
  if(!rows.length)return;
  const tools=document.createElement("details");
  tools.className="block ownership";
  tools.innerHTML=`<summary>核对录像归属</summary>
    <p class="muted">本机比对会跳过同一原片。归属确认后补存头像，保留已有头像。仅保存缩略图，不保存人脸特征。</p>
    <div class="flex"><select aria-label="核对场次">${options(Object.fromEntries(rows.map(r=>[r.session_id,sessionLabel(r)])),sid())}</select>
    <a target="_blank" rel="noopener">回看原片 ↗</a>
    <button type="button">本机匹配学员头像</button><button type="button" hidden></button>
    <button type="button" class="avatar-action" hidden></button></div>
    <small role="status"></small>`;
  panel.appendChild(tools);
  const select=tools.querySelector("select"), note=tools.querySelector("small");
  const [find,accept,save]=tools.querySelectorAll("button");
  const avatarAction=()=>{
    const avatar=rows[0].avatar;
    delete save.dataset.confirm;
    save.hidden=player==="default";
    save.disabled=!!avatar?.url&&avatar.session_id===select.value;
    save.textContent=save.disabled?"当前头像来源":avatar?.url?"用本场更新头像":"确认归属并保存头像";
  };
  const busy=value=>{
    find.disabled=select.disabled=accept.disabled=value;
    avatarAction();
    if(value)save.disabled=true;
  };
  let turn=0;
  select.onchange=()=>{
    ++turn;
    tools.querySelector("a[target]").href=reviewUrl(select.value);
    note.textContent="";accept.hidden=true;find.disabled=false;
    avatarAction();
  };
  select.onchange();
  const post=(url,data)=>get(url,{method:"POST",headers:{"Content-Type":"application/json","X-Control-Token":token},body:JSON.stringify(data)});
  const storePhoto=async(student,session_id,only_missing)=>{
    const avatar=await post("/api/players/training-history/avatar",{player_id:student.player_id,session_id,only_missing});
    if(tools.isConnected)updateAvatar(student,avatar);
  };
  save.onclick=async()=>{
    if(save.dataset.confirm!=="yes"){
      accept.hidden=true;
      save.dataset.confirm="yes";
      save.textContent="确认保存";
      note.textContent="请确认所选录像属于 "+rows[0].player_name+"。将从本场截取单人头像，无法裁剪时使用训练截图。";
      return;
    }
    busy(true);accept.hidden=true;note.textContent="正在本机截取头像…";
    try{
      await storePhoto(rows[0],select.value,false);
      note.textContent="头像已保存至本机数据库。";
    }catch(e){note.textContent=e.message;}
    finally{busy(false);}
  };
  find.onclick=async()=>{
    if(!confirm("仅本次在本机比对录像，核对成功后补存学员头像缩略图。请确认已获相关人员授权。"))return;
    const request=++turn, session_id=select.value;
    accept.hidden=true;busy(true);note.textContent="正在本机比对…";
    try{
      const result=await post("/api/video/face-suggestion",{session_id,consent:true});
      if(turn!==request||!tools.isConnected)return;
      const match=sessions.find(s=>s.player_id===result.player_id);
      if(!match){note.textContent=result.message||"没有可用建议。";return;}
      if(match.player_id===player){
        if(!match.avatar?.url){
          note.textContent="归属一致，正在补存头像…";
          try{await storePhoto(match,session_id,true);}
          catch(e){note.textContent="归属一致，头像未保存。"+e.message;return;}
        }
        note.textContent="核对成功，学员头像已保存在本机。";
        return;
      }
      note.textContent="请先回看，确认后只更改所选场次的归属。";
      accept.hidden=false;accept.textContent="改为 "+match.player_name;
      accept.onclick=async()=>{
        if(!confirm(`确认将「${select.selectedOptions[0].textContent}」归给 ${match.player_name}？`))return;
        busy(true);
        try{
          await post("/api/players/training-history/assign",{session_id,expected_player_id:player,player_id:match.player_id});
          if(!match.avatar?.url){
            try{await storePhoto(match,session_id,true);}
            catch(e){
              note.textContent="归属已修改，头像未保存。"+e.message+" 请刷新后重试。";
              return;
            }
          }
          if(tools.isConnected)location.assign(reviewUrl(session_id)+"&view=growth");
        }catch(e){note.textContent=e.message;busy(false);}
      };
    }catch(e){if(turn===request)note.textContent=e.message;}
    finally{if(turn===request)busy(false);}
  };
}

async function showGrowth(session){
  const panel=el("growth");
  const player=session?.player_id;
  const id=sid();
  if(!player||player==="default"){
    panel.innerHTML='<p class="block">这场训练未绑定学员。请在<a href="/player-compare?view=history">历史管理</a>中确认归属后查看成长记录。</p>';
    ownershipTools(panel,player);
    return;
  }
  panel.textContent="正在读取成长记录…";
  try{
    const data=await get(growthApi(player),{cache:"no-store"});
    if(id!==sid()||panel.hidden)return;
    panel.innerHTML=renderGrowth(data);
    updateAvatar(session,data.avatar);
    ownershipTools(panel,player);
    for(const section of panel.querySelectorAll(".runs")){
      section.ontoggle=async()=>{
        if(!section.open)return;
        for(const run of section.querySelectorAll("[data-run]")){
          if(run.dataset.loaded)continue;
          run.dataset.loaded="1";
          run.textContent="正在核对版本…";
          try{
            const history=await get(growthApi(player,run.dataset.run),{cache:"no-store"});
            run.innerHTML=`<a href="${reviewUrl(run.dataset.run)}">分析于 ${dateText(Number(run.dataset.analyzed))} · ${escapeText(run.dataset.run.slice(-6))} ↗</a>`+
              history.versions.map(versionMarkup).join("");
          }catch(e){delete run.dataset.loaded;run.textContent=e.message;}
        }
      };
    }
  }catch(e){if(id===sid())panel.textContent=e.message;}
}
