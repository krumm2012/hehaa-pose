"use strict";

// These counts describe the visible draft only. Moving between cards never edits a field.
function reviewStops(card){
  const field=key=>card.querySelector('[data-field="'+key+'"]');
  const valid=field("valid_hit")?.checked;
  const needs=field("needs_review"), contact=field("contact_review");
  const stroke=field("actual_stroke_type"), signed=field("practice_confirmed");
  const targets={};
  if(needs?.checked)targets.review=needs;
  if(!valid||!contact)return targets;
  if(contact.value==="unreviewed")targets.contact=contact;
  if(contact.value==="uncertain")targets.uncertain=contact;
  if(needs?.checked||contact.value!=="confirmed"||!signed)return targets;
  if(!stroke?.value||["Unknown","Unclear"].includes(stroke.value)){
    if(stroke)targets.review=stroke;
    return targets;
  }
  if(!signed.checked){
    const fields=[...card.querySelectorAll("[data-coach],[data-rating]")];
    targets.grade=fields.find(input=>input.dataset.coach!=="suggestion" &&
      (!input.value.trim()||input.value==="unreviewed"))||signed;
  }
  return targets;
}

function installReviewGuide(workspace){
  const nav=document.createElement("nav");
  nav.className="review-guide";
  nav.setAttribute("aria-label","整段核查导航");
  const state=document.createElement("span");
  state.setAttribute("role","status");
  const names={contact:"待核触球",review:"需复核",grade:"待补评分",uncertain:"触球存疑"};
  const labels={contact:"核对有效击球的连续帧",review:"检查标记为需复核或类型不明确的动作",
    grade:"查看已确认触球、动作明确且未勾选评分的拍次",uncertain:"回看被遮挡或看不清的触球"};
  const buttons={};
  let cards=[], stops=[], active=null;

  function focusField(field){
    for(let parent=field.parentElement;parent;parent=parent.parentElement){
      if(parent.tagName==="DETAILS")parent.open=true;
    }
    field.scrollIntoView({block:"center"});
    field.focus({preventScroll:true});
  }
  function refresh(){
    cards=[...document.querySelectorAll("[data-annotation-card]")];
    stops=cards.map(reviewStops);
    nav.hidden=!cards.length;
    const i=cards.indexOf(active);
    state.textContent=i<0?"当前表单 · "+cards.length+" 条":"当前表单 · 第 "+(i+1)+" / "+cards.length+" 条";
    for(const [key,button] of Object.entries(buttons)){
      const n=stops.filter(row=>row[key]).length;
      const text=names[key]+" "+n;
      if(button.textContent!==text)button.textContent=text;
      button.disabled=!n;
    }
  }
  nav.append(state);
  for(const [key,name] of Object.entries(names)){
    const button=buttons[key]=document.createElement("button");
    button.type="button";
    button.title="跳至下一条"+name+"。"+labels[key];
    button.onclick=()=>{
      refresh();
      const index=cards.indexOf(active);
      for(let offset=1;offset<=cards.length;offset++){
        const k=(index+offset)%cards.length;
        if(stops[k][key]){
          active=cards[k];
          focusField(stops[k][key]);
          refresh();
          break;
        }
      }
    };
    nav.append(button);
  }
  const submit=document.getElementById("evaluate-current-review");
  if(submit){
    const jump=document.createElement("button");
    jump.type="button";
    jump.textContent="回到提交区";
    jump.onclick=()=>{
      const panel=submit.closest(".review-actions")||submit.parentElement;
      panel.tabIndex=-1;
      focusField(panel);
    };
    nav.append(jump);
  }
  workspace.before(nav);
  document.addEventListener("focusin",event=>{
    const card=event.target.closest?.("[data-annotation-card]");
    if(card && card!==active){active=card;refresh();}
  });
  document.addEventListener("change",event=>{
    if(event.target.closest?.("[data-annotation-card]"))refresh();
  });
  // Reports also create cards during draft import, automatic prefill and manual additions.
  new MutationObserver(changes=>{
    if(changes.some(change=>!nav.contains(change.target) &&
      [...change.addedNodes,...change.removedNodes].some(node=>node.nodeType===1 &&
        (node.matches("[data-annotation-card]")||node.querySelector("[data-annotation-card]")))))refresh();
  }).observe(workspace.parentElement,{subtree:true,childList:true});
  refresh();
  return {refresh};
}
