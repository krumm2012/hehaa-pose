"use strict";
// A legacy report can restore its local copy before it reads the current publication.
// A matching copy is safe even when older browsers did not store the base version.
function reviewDraftConflict(base, version, draft, published){
  if(!draft||base===version)return false;
  if(published)return reviewFingerprint(draft)!==reviewFingerprint(published);
  return Boolean(base);
}

function reviewDraftDifferences(draft,published){
  if(!published)return [];
  const key=row=>row.source_event_id==null?"补录 "+row.annotation_id:"检测 #"+row.source_event_id;
  const rows=doc=>new Map(doc.events.map(row=>[key(row),row]));
  const before=rows(draft), after=rows(published), changes=[];
  if(Boolean(draft.timeline_review_complete)!==Boolean(published.timeline_review_complete))changes.push("整段核查确认不同");
  for(const id of new Set([...before.keys(),...after.keys()])){
    const a=before.get(id),b=after.get(id);
    if(!a||!b){changes.push(id+" · 仅"+(a?"草稿":"最新审核")+"中存在");continue;}
    if(reviewFingerprint({events:[a]})===reviewFingerprint({events:[b]}))continue;
    const fields=[];
    const compare=(name,first,last)=>{
      if((first??null)!==(last??null))fields.push(name+" "+(first??"—")+" → "+(last??"—"));
    };
    for(const [k,name] of Object.entries({start:"开始帧",contact:"触球帧",end:"结束帧"}))
      compare(name,a.frames?.[k],b.frames?.[k]);
    for(const [k,name] of Object.entries({preparation:"准备与引拍",positioning:"移动到位",contact:"击球位置",
      coordination:"身体协调",recovery:"随挥与回位"}))
      compare(name,a.practice_review?.ratings?.[k],b.practice_review?.ratings?.[k]);
    changes.push(id+" · "+(fields.join("，")||"动作、审核状态或备注有变化"));
  }
  return changes;
}

function reviewDraftForRecheck(draft){
  return {...draft,timeline_review_complete:false,events:draft.events.map(row=>({
    ...row,needs_review:true,
    contact_review:row.contact_review==="confirmed"?"unreviewed":row.contact_review,
    coach_review:{...row.coach_review,verdict:"unreviewed"},
    practice_review:{...row.practice_review,confirmed:false}
  }))};
}

function reviewBackupButton(draft){
  const button=document.createElement("button");
  button.type="button";
  button.textContent="备份原草稿";
  button.onclick=()=>{
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([JSON.stringify(draft,null,2)],{type:"application/json"}));
    link.download="swing_review_draft.json";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  return button;
}

// Loaded only by the local panel's advanced view. The signed report on disk is untouched.
(async function bridge(sid) {
  if(typeof collectAnnotations!=="function"||typeof applyImportedReviewToEditor!=="function")return;
  autoRefreshEnabled=false;
  updateRefreshControls();
  const panel=document.createElement("section");
  panel.className="annotation-workspace";
  annotationWorkspace.before(panel);
  const status=document.createElement("p");
  status.setAttribute("role","status");
  panel.append(status);
  // The original report starts with raw fields. Keep them read-only until the user
  // explicitly chooses a starting point, including when a browser draft exists.
  const editors=document.querySelectorAll("#annotation-workspace,#manual-review-workflow,.annotation-box");
  let guide;
  function lock(value){
    for(const editor of editors)editor.inert=value;
    if(!value && !guide && typeof installReviewGuide==="function")guide=installReviewGuide(annotationWorkspace);
  }
  lock(true);
  status.textContent="正在核对本场修订…";
  const existing=()=>restoredBrowserDraft||localStorage.getItem(annotationStorageKey)!==null;
  try{
    await window.workbenchReviewReady;
    const published=typeof lastPublishedReviewState==="object"?lastPublishedReviewState:null;
    if(window.workbenchReviewReady&&!published?.edit_version)
      throw Error("无法读取整段审核版本，请刷新后再试。");
    const restored=restoredBrowserDraft?collectAnnotations():null;
    const readDraft=()=>{
      try{return JSON.parse(localStorage.getItem(annotationStorageKey));}catch{return null;}
    };
    const original=readDraft();
    const config=await (await fetch("/api/config",{cache:"no-store"})).json();
    const state=async()=>{
      const response=await fetch("/api/astra",{method:"POST",headers:{"Content-Type":"application/json","X-Control-Token":config.token},
        body:JSON.stringify({session_id:sid,operation:"state",include_practice:true})});
      const body=await response.json();
      if(!response.ok)throw Error(body.message||body.error);
      return body;
    };
    const data=await state();
    if(!data.edit_version||(published?.edit_version && published.edit_version!==data.edit_version))
      throw Error("加载过程中本场已更新，请刷新核对最新审核。");
    const submit=submitManualReview;
    const applyReview=applyImportedReviewToEditor;
    applyImportedReviewToEditor=(...args)=>{
      const result=applyReview(...args);
      guide?.refresh();
      return result;
    };
    let version=data.edit_version;
    // Store the base alongside the browser copy only. Never attach it to a signed
    // document, an exported file, or a different draft written by another tab.
    function rememberBase(payload){
      if(!payload)return;
      try{
        const stored=readDraft();
        if(stored&&stored._workbenchBase!==version&&reviewFingerprint(stored)===reviewFingerprint(payload))
          localStorage.setItem(annotationStorageKey,JSON.stringify({...stored,_workbenchBase:version}));
      }catch{ /* Untagged drafts are reconciled with the latest publication on re-entry. */ }
    }
    const save=saveAnnotations;
    saveAnnotations=()=>{
      const saved=save();
      rememberBase(saved);
      return saved;
    };
    const render=renderReviewState;
    renderReviewState=updated=>{
      render(updated);
      guide?.refresh();
      if(!updated?.edit_version||updated.edit_version===version)return;
      version=updated.edit_version;
      rememberBase(updated.annotations);
      if(parent!==window)parent.postMessage({type:"manual-review-update",session_id:sid},location.origin);
    };
    if(typeof manualReviewRequestHeaders==="function"){
      const readHeaders=manualReviewRequestHeaders;
      manualReviewRequestHeaders=async()=>({...await readHeaders(),"X-Manual-Review-Version":version});
    }
    let publishing=false;
    submitManualReview=async payload=>{
      if(publishing||annotationWorkspace.inert)return;
      publishing=true;
      try{
        const latest=await state();
        if(latest.edit_version!==version){
          throw Error("本场已在其他页面更新。请保留草稿，刷新并核对新修订后再提交。");
        }
        const impact=latest.practice?.impact;
        const plans=impact?.ai_plans||impact?.signed_plans||0;
        const results=impact?.comparisons||0;
        if((plans||results)&&!window.confirm("本次提交会影响 "+plans+" 项"+(impact.ai_plans?" AI 暂评":"签分")+"练习，另有 "+results+
            " 条复测使用了本场录像。原记录会保留，版本变化后需重新核对基线和对照。继续提交？"))return;
        await submit(payload);
      }catch(error){setReviewStatus("核对修订失败","error",error.message);}
      finally{publishing=false;}
    };
    const base=original&&restored&&reviewFingerprint(original)===reviewFingerprint(restored)?
      original._workbenchBase:null;
    if(reviewDraftConflict(base,version,restored,published?.annotations)){
      panel.classList.add("review-conflict");
      status.textContent="本机草稿与最新审核不一致。可先备份。若沿用草稿，将保留文字、帧号和分值，清除原有确认与签分，每拍都需重新核对。";
      const changes=reviewDraftDifferences(restored,published?.annotations);
      if(changes.length){
        const list=document.createElement("details");
        const head=document.createElement("summary");
        head.textContent="查看 "+changes.length+" 处差异 · 本机草稿 → 最新审核";
        list.append(head);
        for(const line of changes){
          const p=document.createElement("p");
          p.textContent=line;
          list.append(p);
        }
        panel.append(list);
      }
      const actions=document.createElement("div");
      actions.className="review-conflict-actions";
      panel.append(actions,reviewBackupButton(restored));
      const choose=(text,documentToUse,message)=>{
        const button=document.createElement("button");
        button.type="button";
        button.textContent=text;
        actions.append(button);
        button.onclick=async()=>{
          actions.inert=true;
          try{
            const latest=await state();
            if(latest.edit_version!==version||JSON.stringify(readDraft())!==JSON.stringify(original))
              throw Error("审核或本机草稿又有更新。请备份后刷新，未覆盖任何内容。");
            if(!applyImportedReviewToEditor(documentToUse))throw Error("未能载入，请检查原事件和帧号。");
            actions.remove();
            status.textContent=message;
            lock(false);
          }catch(error){status.textContent=error.message;actions.inert=false;}
        };
      };
      if(published?.annotations)
        choose("使用最新审核",published.annotations,"已载入最新审核。本页关闭前仍可备份原草稿。");
      choose("用旧草稿重新核对",reviewDraftForRecheck(restored),"已撤销原确认和签分。请逐拍核对，再确认整段。");
      return;
    }
    if(restored||published?.annotations)rememberBase(collectAnnotations());
    if(!data.items||data.manual){lock(false);panel.remove();return;}
    const draft=existing();
    const payload=collectAnnotations();
    const initial=JSON.stringify(payload);
    const preview=[];
    for(const row of data.items){
      const src=row.case.source_event_id;
      const event=data.events.find(e=>e.event_id===row.event_id);
      let item=src==null?null:payload.events.find(e=>e.source_event_id===src);
      if(src!=null&&!item)throw Error("原始事件与当前修订不匹配");
      if(!item&&!event)continue;
      if(!item){
        item={source_event_id:null,annotation_id:"astra-added-"+row.case.case,issue_tags:["missed_event"]};
        payload.events.push(item);
      }
      const human=row.human;
      item.annotation_origin="model_assisted_review";
      item.valid_hit=Boolean(event);
      item.count_correct=src!=null&&Boolean(event);
      item.needs_review=!human||human.action==="insufficient";
      if(event){
        item.frames={start:event.start_frame,contact:event.contact_frame,end:event.end_frame,peak:null};
        item.actual_stroke_type=event.stroke_type==="Unknown"?"Unclear":event.stroke_type;
      }
      item.note=human?.note||"";
      preview.push(`第 ${row.case.case} 拍　${src==null?"新增":row.case.original.join(" / ")} → ${event?[event.start_frame,event.contact_frame,event.end_frame].join(" / "):"排除"}`);
    }
    payload.timeline_review_complete=false;
    status.textContent=draft?"已有浏览器草稿，已保留。请对照下方逐拍修订核查草稿。":
      "只带入动作、帧号、有效性和备注，连续帧触球确认与正式评分仍需独立完成。";
    const list=document.createElement("p");
    list.style.whiteSpace="pre-line";
    list.textContent=preview.join("\n");
    const button=document.createElement("button");
    button.type="button";
    button.textContent="从已复核结果开始";
    const keep=document.createElement("button");
    keep.type="button";
    keep.textContent=draft?"继续编辑已有草稿":"从原始检测重新核查";
    const begin=message=>{
      status.textContent=message;
      button.remove();
      keep.remove();
      lock(false);
    };
    keep.onclick=()=>begin(draft?"已保留浏览器草稿，请核对逐拍修订后提交。":"本次从原始检测开始，未带入逐拍修订。");
    panel.append(list);
    if(!draft)panel.append(button);
    panel.append(keep);
    button.onclick=async()=>{
      button.disabled=keep.disabled=true;
      try{
        const latest=await state();
        if(latest.revision_id!==data.revision_id||latest.manual||existing()||JSON.stringify(collectAnnotations())!==initial)
          throw Error("已有编辑或版本发生变化，未覆盖。请重新核对。");
        if(!applyImportedReviewToEditor(payload))throw Error("当前标注未能导入，请检查事件或帧号。");
        begin("已带入当前修订。请核查整段视频后再提交，尚未签署正式评分。");
      }catch(e){status.textContent=e.message;keep.disabled=false;}
    };
  }catch(e){status.textContent="无法同步修订 · "+e.message;}
})(document.currentScript.dataset.session);
