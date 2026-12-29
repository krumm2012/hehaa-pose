"use strict";
function showStudentAvatar(container, student){
  if(!container)return;
  container.hidden=!student || student.player_id==="default";
  const initial=Array.from(student?.player_name||"学")[0];
  container.textContent=initial;
  if(container.hidden||!student.avatar?.url)return;
  let url;
  try { url=new URL(student.avatar.url,location.origin); } catch { return; }
  if(url.origin!==location.origin||url.pathname!=="/api/players/avatar"||
     url.searchParams.get("player_id")!==student.player_id)return;
  const image=document.createElement("img");
  image.alt="";
  image.onerror=()=>{if(image.parentNode===container)container.textContent=initial;};
  image.src=url.href;
  container.replaceChildren(image);
}
function initStudentPicker(getStudents, selectId, refreshId){
  const el=id=>document.getElementById(id);
  const trigger=el("student-trigger"),list=el("student-list"),select=el(selectId);
  let active=-1;
  function close(){
    list.hidden=true;
    trigger.setAttribute("aria-expanded","false");
    trigger.removeAttribute("aria-activedescendant");
  }
  function highlight(index){
    if(!list.children.length)return;
    list.children[active]?.classList.remove("highlight");
    active=Math.max(select.options[0].disabled?1:0,Math.min(list.children.length-1,index));
    const row=list.children[active];
    row.classList.add("highlight");
    trigger.setAttribute("aria-activedescendant",row.id);
    row.scrollIntoView({block:"nearest"});
  }
  function choose(index){
    close();
    trigger.focus({preventScroll:true});
    if(index===select.selectedIndex)return;
    select.selectedIndex=index;
    select.dispatchEvent(new Event("change",{bubbles:true}));
  }
  function open(){
    const students=new Map(getStudents().map(s=>[s.player_id,s]));
    list.replaceChildren();
    for(const option of select.options){
      const student=students.get(option.value);
      if(!student){
        const placeholder=document.createElement("div");
        placeholder.hidden=true;list.append(placeholder);continue;
      }
      const row=document.createElement("div");
      row.className="student-option";
      row.id="student-option-"+option.index;
      row.setAttribute("role","option");
      row.setAttribute("aria-selected",String(option.selected));
      const photo=document.createElement("span");
      photo.className="student-avatar";
      photo.setAttribute("aria-hidden","true");
      showStudentAvatar(photo,student);
      if(student.player_id==="default"){photo.hidden=false;photo.textContent="?";}
      const name=document.createElement("span");
      name.className="name";
      name.textContent=student.player_id==="default"?"待归属":student.player_name;
      const count=document.createElement("small");
      count.textContent=student.growth_recordings+" 段";
      row.append(photo,name,count);
      row.onclick=()=>choose(option.index);
      list.append(row);
    }
    list.hidden=false;
    trigger.setAttribute("aria-expanded","true");
    highlight(select.selectedIndex);
  }
  trigger.onclick=()=>list.hidden?open():close();
  trigger.onkeydown=e=>{
    if(e.key==="Tab"){close();return;}
    if(e.key==="Escape"){close();return;}
    if(!["ArrowDown","ArrowUp","Home","End","Enter"," "].includes(e.key))return;
    e.preventDefault();
    if(list.hidden){open();return;}
    if(e.key==="Enter"||e.key===" ")choose(active);
    else if(e.key==="Home"||e.key==="End")highlight(e.key==="Home"?0:list.children.length-1);
    else highlight(active+(e.key==="ArrowDown"?1:-1));
  };
  document.addEventListener("pointerdown",e=>{
    if(!list.hidden&&!trigger.parentElement.contains(e.target))close();
  });
  select.addEventListener("change",close);
  el(refreshId).addEventListener("click",close);
  return close;
}
