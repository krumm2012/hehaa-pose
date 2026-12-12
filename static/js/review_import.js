"use strict";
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
  function lock(value){for(const editor of editors)editor.inert=value;}
  lock(true);
  status.textContent="正在核对本场修订…";
  const existing=()=>restoredBrowserDraft||localStorage.getItem(annotationStorageKey)!==null;
  try{
    const config=await (await fetch("/api/config",{cache:"no-store"})).json();
    const state=async()=>{
      const response=await fetch("/api/astra",{method:"POST",headers:{"Content-Type":"application/json","X-Control-Token":config.token},
        body:JSON.stringify({session_id:sid,operation:"state"})});
      const body=await response.json();
      if(!response.ok)throw Error(body.message||body.error);
      return body;
    };
    const data=await state();
    const submit=submitManualReview;
    submitManualReview=async payload=>{
      try{
        const latest=await state();
        if(!latest.manual&&latest.event_revision_id!==data.event_revision_id){
          throw Error("逐拍结果已更新。草稿已保留，请刷新并核对新修订后再提交。");
        }
        await submit(payload);
        if(parent!==window)parent.postMessage({type:"manual-review-update",session_id:sid},location.origin);
      }catch(error){setReviewStatus("核对修订失败","error",error.message);}
    };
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
