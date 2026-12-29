const {test}=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {join}=require('node:path');
const vm=require('node:vm');

const script=readFileSync(join(__dirname,'..','static/js/review_import.js'),'utf8');
function annotations(grade){
  return {timeline_review_complete:true,events:[{
    source_event_id:1,frames:{start:0,contact:4,end:10},needs_review:false,
    contact_review:'confirmed',coach_review:{verdict:'supported',observed_fact:'保留观察'},
    practice_review:{confirmed:true,ratings:{contact:grade}}
  }]};
}
async function editor({base='old',version='new',published=annotations(3),copy=annotations(2),restored=true,
                       loaded=version}={}){
  const node=()=>({children:[],append(...items){this.children.push(...items);},
    remove(){this.removed=true;},setAttribute(){},classList:{add(){}}});
  const workspace=node();
  workspace.before=p=>{workspace.panel=p;};
  const requests=[], applied=[], notices=[];
  const ctx=vm.createContext({
    document:{currentScript:{dataset:{session:'sid'}},querySelectorAll:()=>[workspace],createElement:node},
    window:{workbenchReviewReady:Promise.resolve()},origin:'http://127.0.0.1',location:{origin:'http://127.0.0.1'},
    parent:{postMessage:msg=>notices.push(msg)},annotationWorkspace:workspace,annotationStorageKey:'draft',
    localStorage:{getItem(){return ctx.stored;},setItem(k,value){ctx.stored=value;}},
    stored:JSON.stringify({...copy,_workbenchBase:base}),restoredBrowserDraft:restored,
    lastPublishedReviewState:{annotations:published,edit_version:loaded},
    form:copy, current:version,updateRefreshControls(){},autoRefreshEnabled:true,
    reviewFingerprint:doc=>JSON.stringify([doc.timeline_review_complete,doc.events]),
    collectAnnotations:()=>ctx.form,
    saveAnnotations(){ctx.stored=JSON.stringify(ctx.form);return ctx.form;},
    applyImportedReviewToEditor(doc){applied.push(doc);ctx.form=doc;ctx.saveAnnotations();return doc;},
    renderReviewState(){}, setReviewStatus(title,_,message){ctx.message=title+' '+message;},
    manualReviewRequestHeaders:async()=>({'X-Manual-Review-Report':'demo'}),
    submitManualReview:async payload=>{
      requests.push({payload,headers:await ctx.manualReviewRequestHeaders()});
      ctx.renderReviewState({edit_version:'submitted',annotations:payload});
    },
    fetch:async url=>({ok:true,json:async()=>url==='/api/config'?{}:{manual:true,edit_version:ctx.current}})
  });
  await vm.runInContext(script,ctx);
  function find(el,text){
    if(el.removed)return;
    if(el.textContent===text)return el;
    for(const child of el.children){
      const result=find(child,text);
      if(result)return result;
    }
  }
  return {ctx,workspace,requests,applied,notices,button:name=>find(workspace.panel,name),
    message:()=>workspace.panel.children[0].textContent};
}

test('旧版与未记录版本的分歧草稿只读，可查看变化、备份或切回最新签分',async()=>{
  for(const base of ['old',null]){
    const {ctx,workspace,requests,button,applied}=await editor({base});
    assert.equal(workspace.inert,true);
    assert.ok(button('备份原草稿'));
    assert.ok(button('检测 #1 · 击球位置 2 → 3'));
    await ctx.submitManualReview(ctx.form);
    assert.equal(requests.length,0);
    await button('使用最新审核').onclick();
    assert.equal(workspace.inert,false);
    assert.equal(applied.length,1);
    assert.equal(ctx.form.events[0].practice_review.ratings.contact,3);
    assert.equal(JSON.parse(ctx.stored)._workbenchBase,'new');
    assert.ok(button('备份原草稿'));
  }
});
test('重新核对只保留输入，不沿用旧确认，提交携带当前版本且不污染正文',async()=>{
  const {ctx,button,requests,notices}=await editor();
  await button('用旧草稿重新核对').onclick();
  const event=ctx.form.events[0];
  assert.equal(ctx.form.timeline_review_complete,false);
  assert.equal(event.needs_review,true);
  assert.equal(event.coach_review.verdict,'unreviewed');
  assert.equal(event.coach_review.observed_fact,'保留观察');
  assert.equal(event.contact_review,'unreviewed');
  assert.equal(event.practice_review.ratings.contact,2);
  assert.equal(event.practice_review.confirmed,false);
  await ctx.submitManualReview(ctx.form);
  assert.equal(requests.length,1);
  assert.equal(requests[0].headers['X-Manual-Review-Version'],'new');
  assert.equal(requests[0].headers['X-Manual-Review-Report'],'demo');
  assert.ok(!('_workbenchBase' in requests[0].payload));
  assert.equal(JSON.parse(ctx.stored)._workbenchBase,'submitted');
  assert.equal(notices.length,1);
});
test('同版本草稿与完全一致的旧副本无须重新确认，提交前仍要防止覆盖',async()=>{
  for(const options of [{base:'new'},{copy:annotations(3),base:null},{restored:false,copy:annotations(3)}]){
    const {ctx,workspace,requests}=await editor(options);
    assert.equal(workspace.inert,false);
    assert.equal(JSON.parse(ctx.stored)._workbenchBase,'new');
    ctx.current='other';
    await ctx.submitManualReview(ctx.form);
    assert.equal(requests.length,0);
    assert.match(ctx.message,/其他页面更新/);
  }
});
test('读取报告和打开工作台之间、选择冲突处理期间的变更都阻止写入',async()=>{
  const pending=await editor({loaded:'previous'});
  assert.equal(pending.workspace.inert,true);
  assert.match(pending.message(),/加载过程中/);
  for(const stage of ['server','browser']){
    const {ctx,workspace,button,applied,message}=await editor();
    if(stage==='server')ctx.current='newer';
    else ctx.stored=JSON.stringify(annotations(4));
    await button('使用最新审核').onclick();
    assert.equal(applied.length,0);
    assert.equal(workspace.inert,true);
    assert.match(message(),/未覆盖/);
  }
});
