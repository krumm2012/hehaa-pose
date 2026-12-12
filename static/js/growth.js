"use strict";
// Same-origin, student-scoped reads. Fetch per-swing history only when expanded.
const versionLabel={raw:"原始检测",astra:"Astra 初评",correction:"人工复核",reassessment:"修订后重评",
  manual:"整段定稿",draft:"整段草稿",practice:"练习与复测",replay:"独立重跑对照"};
const dateText=ts=>new Date(ts*1000).toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",year:"numeric",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false});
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
    <div class="growth-row"><div><b>${dateText(row.first_seen).split(" ")[0]}</b>
      <small>${row.runs.length>1?row.runs.length+" 次分析 · 已合并":row.kind==="manual"?"已核对动作与边界":note}</small></div>
    <div><div class="bar-head"><b>${row.count} 拍</b><small>${types||"未检测到挥拍"}</small></div>
      <div class="track"><div style="width:${100*row.count/max}%"></div></div></div>
    <div><strong>${focus|| (row.kind==="raw"?"待复核":note)}</strong>
      <small>${row.signed?"正式评分 "+row.signed+" 拍":focus?(action.planned?"已安排复测":"可建立复测"):"暂无签署评分"}</small></div>
    <a href="${reviewUrl(row.session_id,action?.position)}">${action?"回看第 "+action.position+" 拍":"查看复盘"} ↗</a></div>
    ${row.retests.map(t=>`<p>${side[t.stroke]||"动作"} · ${dimensions[t.focus]}暂评中位数　${t.before}（${t.n_before} 拍）→ ${t.after}（${t.n_after} 拍）　<a href="${reviewUrl(t.target)}">${followUp[t.follow_up]} ↗</a><br>${escapeText(t.note)}</p>`).join("")}
    <details class="runs"><summary>查看 ${countBy(row.runs,"versions")} 个版本</summary>
      ${row.runs.map(r=>`<div class="run" data-run="${escapeText(r.session_id)}"></div>`).join("")}
    </details></article>`;
}

function renderGrowth(data){
  const rows=data.sessions, retests=rows.flatMap(r=>r.retests);
  const focusRow=rows.find(r=>r.drills.length), drill=focusRow?.drills[0];
  const max=Math.max(1,...rows.map(r=>r.count));
  const comparison="/player-compare?player_id="+encodeURIComponent(data.player_id);
  return `<div class="growth-title"><h2>${escapeText(data.player_name)} · 成长记录</h2><a href="${comparison}">详细指标与历史管理 ↗</a></div>
    <div class="stats">${[["训练录像",rows.length+" 段",data.analyses+" 次分析，按原片去重"],
       ["记录挥拍",countBy(rows,"count")+" 拍","含待复核候选"],["人工签署评分",countBy(rows,"signed")+" 拍","与 AI 暂评分开"],
       ["同条件复测",retests.length+" 次",retests.length?"按动作与训练重点对比":"尚无可比记录"]].map(([label,value,hint])=>
         `<div><small>${label}</small><strong>${value}</strong><small>${hint}</small></div>`).join("")}</div>
    ${data.unindexed||data.failed?`<p class="review-help">待同步 ${data.unindexed} 场，分析失败 ${data.failed} 场，均未计入。</p>`:""}
    ${drill?`<section class="focus-card"><div><small>最近可用练习</small><h3>${dimensions[drill.focus]}</h3></div>
       <div><p>${escapeText(drill.drill)}</p><small>复测标准　${escapeText(drill.check)}</small></div>
       <a href="${reviewUrl(focusRow.session_id,drill.position)}#practice-plan">${drill.planned?"查看任务":"安排复测"} →</a></section>`:""}
    <div class="growth-title"><h3>训练时间线</h3><small>按首次分析日期排列 · 条形长度表示挥拍数</small></div>
    <section class="growth-list">${rows.map(r=>rowMarkup(r,max)).join("")||"<p>暂无训练记录</p>"}</section>
    <p class="muted">同一原片的多次分析保留在版本记录里。只有同学员、同标定、同动作、同维度并确认喂球条件相同的复测，才显示前后暂评。</p>`;
}

async function showGrowth(session){
  const panel=el("growth");
  const player=session?.player_id;
  const id=sid();
  if(!player||player==="default"){
    panel.innerHTML='<p class="block">这场训练未绑定学员。请在<a href="/player-compare">历史管理</a>中确认归属后查看成长记录。</p>';
    return;
  }
  panel.textContent="正在读取成长记录…";
  try{
    const data=await get(growthApi(player),{cache:"no-store"});
    if(id!==sid()||panel.hidden)return;
    panel.innerHTML=renderGrowth(data);
    for(const section of panel.querySelectorAll(".runs")){
      section.ontoggle=async()=>{
        if(!section.open)return;
        for(const run of section.querySelectorAll("[data-run]")){
          if(run.dataset.loaded)continue;
          run.dataset.loaded="1";
          run.textContent="正在核对版本…";
          try{
            const history=await get(growthApi(player,run.dataset.run),{cache:"no-store"});
            run.innerHTML=`<a href="${reviewUrl(run.dataset.run)}">分析记录 · ${escapeText(run.dataset.run.slice(-6))} ↗</a>`+
              history.versions.map(versionMarkup).join("");
          }catch(e){delete run.dataset.loaded;run.textContent=e.message;}
        }
      };
    }
  }catch(e){if(id===sid())panel.textContent=e.message;}
}
