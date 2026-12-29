const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

function page() {
  const root = join(__dirname, '..');
  const nodes = new Map();
  const element = id => {
    if (!nodes.has(id)) nodes.set(id, { children: [], querySelectorAll: () => [], addEventListener(){}, value: '' });
    return nodes.get(id);
  };
  const html = readFileSync(join(root, 'astra.html'), 'utf8');
  const code = readFileSync(join(root, 'static/js/astra.js'), 'utf8');
  const ctx = vm.createContext({
    document: { getElementById: element, addEventListener(){} },
    fetch: () => new Promise(() => {}),
  });
  vm.runInContext(readFileSync(join(root, 'static/js/session_label.js'), 'utf8'), ctx);
  vm.runInContext(readFileSync(join(root, 'static/js/student_picker.js'), 'utf8'), ctx);
  vm.runInContext(readFileSync(join(root,'static/js/coach_workspace.js'),'utf8'),ctx);
  vm.runInContext(code, ctx);
  const row = {
    case: { case: 2, original: [12, 17, 24], candidates: [17] }, event_id: 2,
    calibration: { start: 12, contact: 17, end: 24, stroke: 'Forehand', evidence: [12, 17], observation: '<img src=x>' },
    coaching: { focus: 'none', dimensions: Object.fromEntries(
      ['preparation','positioning','contact','coordination','recovery'].map(key=>[key,{rating:null, evidence:[]}])
    ) },
    audit: { evidence: [17] }, priority: 'required'
  };
  ctx.row = row;
  vm.runInContext('current={items:[row],events:[],revision_id:"r"}; selected=2; detail(row)',ctx);
  return { html, ctx, element };
}

test('Astra manual controls have distinct IDs and preserve user-entered frame zero', async () => {
  const { html, ctx, element } = page();
  const markup = html + element('detail').innerHTML;
  const ids = [...markup.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
  assert.equal(ids.length, new Set(ids).size);
  assert.ok(markup.includes('&lt;img src=x&gt;'));
  for (const id of ['start','contact','end','proof']) assert.ok(markup.includes('id="'+id+'" type="number"'));
  Object.assign(element('start'), { value: '0' });
  element('contact').value = '16';
  element('end').value = '24';
  element('proof').value = '17';
  element('valid').checked = true;
  element("reviewer").value = "test";
  element("note").value = "正面观察";
  vm.runInContext("times={0:0,16:.64,17:.68,24:.96}",ctx);
  let sent;
  ctx.fetch = async (_, options) => {
    sent = JSON.parse(options.body);
    return { ok: true, json: async () => ({items:[],events:[]}) };
  };
  await vm.runInContext('save({dataset:{action:"correct"}})',ctx);
  assert.deepEqual([sent.operation,sent.action,sent.case,sent.start,sent.contact,sent.end,sent.evidence_frame],
                   ['feedback','correct',2,0,16,24,17]);
});

test('Astra frame controls seek on the media PTS timeline across gaps', () => {
  const { ctx, element } = page();
  const player = element('video');
  player.pause = () => {};
  vm.runInContext('frames=[11,17,24]; times={11:0,17:.315,24:.63}; jump(17)',ctx);
  assert.equal(player.currentTime, .315);
  element('next').onclick();
  assert.equal(player.currentTime, .63);
  element('prev').onclick();
  assert.equal(player.currentTime, .315);
});

test('Unresolved contact needs a note and explicit choice, never defaults to playback or proof', async () => {
  const { ctx, element } = page();
  ctx.row.calibration.verdict='valid';
  ctx.row.calibration.contact=null;
  vm.runInContext('times={12:0,17:.4,20:.5,24:.8}; frames=[12,17,20,24]; detail(row)',ctx);
  assert.match(element('detail').innerHTML,/disabled data-action="confirm"/);
  for(const [key,value] of Object.entries({reviewer:'test',proof:'17',start:'12',end:'24',note:'  '}))
    element(key).value=value;
  const player=element('video');
  Object.assign(player,{readyState:2,currentTime:.5,pause(){}});
  const requests=[];
  ctx.fetch=async(_,options)=>{
    requests.push(JSON.parse(options.body));
    return {ok:true,json:async()=>({items:[],events:[]})};
  };
  await vm.runInContext('save({dataset:{action:"correct"}})',ctx);
  assert.equal(requests.length,0);
  assert.match(element('review-error').textContent,/观察到的事实和视角.*触球帧/);
  vm.runInContext('pickFrame("proof")',ctx);
  assert.equal(element('proof').value,'20');
  assert.equal(element('contact').value,'');
  element('note').value='镜面遮挡';
  await vm.runInContext('save({dataset:{action:"insufficient"}})',ctx);
  assert.equal(requests[0].contact,null);
  assert.equal(requests[0].evidence_frame,20);
  assert.equal(requests[0].action,'insufficient');
});

test('Effective frame controls and audit preserve the reviewed contact rather than the first AI candidate', () => {
  const { ctx, element }=page();
  ctx.row.human={action:'correct',evidence_frame:17,decision:{start:13,contact:20,end:23,stroke:'Forehand',verdict:'valid'}};
  ctx.row.priority='reviewed';
  ctx.row.reassessment={frames:[13,17,20,23],coaching:ctx.row.coaching,audit:{reason:'重评测例',calibration:'uncertain',coaching:'support',evidence:[20]}};
  vm.runInContext('current.events=[{event_id:2,start_frame:13,contact_frame:20,end_frame:23,stroke_type:"Forehand"}];detail(row)',ctx);
  assert.match(element('anchors').innerHTML,/触球 <b>F20/);
  assert.match(element('detail').innerHTML,/触球 F17 → F20/);
  assert.match(element('detail').innerHTML,/重评测例/);
  assert.match(element('detail').innerHTML,/重评存疑/);
  assert.doesNotMatch(element('detail').innerHTML,/建立复测任务/);
  vm.runInContext('current.pending=[2];delete row.reassessment;detail(row)',ctx);
  assert.match(element('detail').innerHTML,/旧评分与练习已停用/);
  assert.doesNotMatch(element('detail').innerHTML,/满分|每项 5 分/);
});

test('Embedded editor can refresh the summary for its own session only', async () => {
  const { ctx, element }=page();
  const frame=element('legacy').contentWindow={};
  ctx.location={origin:'http://localhost'};
  element('session').value='training';
  let requests=0;
  ctx.fetch=async()=>{
    requests++;
    return {ok:true,json:async()=>({manual:true,manual_status:'draft',events:[]})};
  };
  const event={source:frame,origin:ctx.location.origin,data:{type:'manual-review-update',session_id:'training'}};
  await ctx.updateOverview({...event,source:{}});
  await ctx.updateOverview({...event,origin:'http://other.example'});
  await ctx.updateOverview({...event,data:{...event.data,session_id:'other'}});
  assert.equal(requests,0);
  await ctx.updateOverview(event);
  assert.equal(requests,1);
  assert.match(element('summary').innerHTML,/草稿待核查/);
  assert.match(element('summary').innerHTML,/人工签署评分 0 拍/);
});

test('Session label hides hashed upload names and stream addresses', () => {
  const { ctx }=page();
  const label=source_name=>ctx.sessionLabel({display_time:'今天',player_name:'测试',event_count:3,source_name});
  assert.equal(label('a'.repeat(32)+'.mp4'),'今天 · 测试 · 3 拍');
  assert.equal(label('rtsp://example.invalid/path'),'今天 · 测试 · 3 拍');
  assert.match(label('练习.mp4'),/练习.mp4/);
});

test('Growth timeline keeps replays separate from accepted drills and escapes historical text', () => {
  const { ctx }=page();
  vm.runInContext(readFileSync(join(__dirname,'..','static/js/growth.js'),'utf8'),ctx);
  const view=ctx.renderGrowth({player_name:'<name>',player_id:'one',analyses:2,sessions:[{
    session_id:'s',first_seen:1,strokes:{Forehand:1},kind:'reassessment',reviewed:1,signed:0,count:1,
    drills:[{position:2,focus:'contact',drill:'<img>',check:'复查'}],retests:[],runs:[{versions:3},{versions:1}]
  }]});
  assert.match(view,/查看 4 个版本/);
  assert.match(view,/首次分析时间 · 未读到 OSD/);
  const stamp=Date.parse("2026-12-07T15:15:17+08:00")/1000;
  const row={training_timestamp:stamp,recorded_at:stamp,first_seen:1,time_basis:"osd_inferred",runs:[],
    session_id:"abc",strokes:{},drills:[],retests:[],count:1};
  assert.match(ctx.rowMarkup(row,1),/2026\/12\/07 15:15:17[\s\S]+OSD 回推/);
  assert.match(ctx.sessionLabel({...row,timestamp:1}),/15:15:17 · OSD 回推/);
  assert.match(view,/case=2#practice-plan/);
  assert.doesNotMatch(view,/<img>|<name>/);
  const version=ctx.versionMarkup({kind:'replay',version_id:'r',swings:[{
    position:2,frames:[0,3,5],included:true,reason:'<script>',ratings:{contact:3}
  }]});
  assert.match(version,/不计为复测/);
  assert.match(version,/F0 \/ F3 \/ F5/);
  assert.doesNotMatch(version,/当前采用|<script>/);
});

test('Growth selector groups by owner, uses ledger counts and filters the session picker',()=>{
  const {ctx,element}=page();
  ctx.testRows=[
    {session_id:'first',player_id:'p1',player_name:'A',growth_recordings:1},
    {session_id:'replay',player_id:'p1',player_name:'A',growth_recordings:1},
    {session_id:'other',player_id:'p2',player_name:'B',growth_recordings:0},
  ];
  assert.deepEqual(Object.fromEntries(ctx.studentGroups(ctx.testRows)),{p1:'A · 1 段',p2:'B · 0 段'});
  vm.runInContext('sessions=testRows;studentSessions("p1","replay")',ctx);
  assert.match(element('session').innerHTML,/value="replay" selected/);
  assert.doesNotMatch(element('session').innerHTML,/other/);
  vm.runInContext('studentSessions("p2")',ctx);
  assert.doesNotMatch(element('session').innerHTML,/first|replay/);
});

function playbackPage() {
  const {ctx,element}=page();
  const player=element('video'),button=element('drill-link');
  const scheduled=new Map();
  let id=0;
  Object.assign(ctx,{
    requestAnimationFrame:fn=>{scheduled.set(++id,fn);return id;},
    cancelAnimationFrame:key=>scheduled.delete(key),
    setTimeout,clearTimeout,
  });
  button.classList={add(){},remove(){}};
  Object.assign(player,{readyState:3,currentTime:0,playbackRate:1.25,paused:true,
    pause(){this.paused=true;},play(){this.paused=false;this.onplaying();return Promise.resolve();}});
  vm.runInContext('frames=[0,8,17,19];times={0:0,8:.304,17:.664,19:.79};positionVideo(row,{start_frame:0,contact_frame:8,end_frame:17},[])',ctx);
  return {ctx,element,button,player,scheduled};
}

test('Stopped live sessions play the annotated timeline, without a cloud retry or source-time label',async()=>{
  const {ctx,element,player,button}=playbackPage();
  Object.assign(ctx,{URLSearchParams,location:{search:'?session_id=live&case=1'}});
  element('session').value='live';
  element('filter').value='all';
  const calls=[];
  const state={job:{status:'failed',stage:'old failure'},media_kind:'recording',can_review:false,
    source:'raw',media_notice:'直播回放仅供本机查看',pending:[],configured:false,has_media:true,
    events:[{event_id:1,stroke_type:'Forehand',start_frame:7,contact_frame:8,end_frame:10}]};
  ctx.fetch=async url=>{
    calls.push(url);
    return {ok:true,json:async()=>url==='/api/astra'?state:{7:0,8:.037,10:.101}};
  };
  await ctx.load(false);
  assert.deepEqual(calls,['/api/astra','/api/astra/timeline?session_id=live&media=recording']);
  assert.equal(player.src,'/api/astra/video?session_id=live&media=recording');
  assert.equal(player.currentTime,.037);
  assert.equal(element('time').textContent,'F8 · 回放 0.037 s');
  assert.equal(button.hidden,false);
  element('next').onclick();
  assert.equal(player.currentTime,.101);
  assert.match(element('time').textContent,/F10/);
  for(const id of ['review-start','interrupted','error','reassess-panel'])assert.equal(element(id).hidden,true);
  assert.match(element('notice').textContent,/直播回放/);
  await element('run').onclick();
  assert.equal(calls.length,2);
  Object.assign(state,{job:{},media_kind:'source',can_review:true,configured:true});
  await ctx.load(false);
  assert.equal(element('review-start').hidden,false);
  assert.equal(player.src,'/api/astra/video?session_id=live');
  assert.equal(element('time').textContent,'F8 · 0.037 s');
});

test('Clip-only sessions follow original event IDs, hiding unindexed controls and clearing unmapped shots',()=>{
  const {ctx,element,player,button}=playbackPage();
  element('session').value='live';
  player.removeAttribute=key=>{delete player[key];};
  vm.runInContext('current={media_kind:"clip",clip_event_ids:[3],source:"manual"};times={};frames=[]',ctx);
  ctx.positionVideo(ctx.row,{event_id:2,source_event_id:3},[]);
  assert.equal(player.src,'/api/astra/video?media=clip&session_id=live&event_id=3');
  assert.equal(player.hidden,false);
  assert.equal(element('transport').hidden,true);
  assert.equal(button.hidden,true);
  ctx.positionVideo(ctx.row,{event_id:3,source_event_id:null},[]);
  assert.equal(player.src,undefined);
  assert.equal(player.hidden,true);
  assert.match(element('media-error').textContent,/没有对应/);
});

test('Incomplete recording maps fall back to verified clips without keeping stale frame controls',async()=>{
  const {ctx,element,player}=playbackPage();
  Object.assign(ctx,{URLSearchParams,location:{search:'?session_id=live'}});
  player.removeAttribute=key=>{delete player[key];};
  element('session').value='live';
  element('filter').value='all';
  ctx.fetch=async url=>url==='/api/astra'?{ok:true,json:async()=>({
    job:{},source:'raw',media_kind:'recording',clip_event_ids:[3],has_media:true,can_review:false,
    media_notice:'直播回放',events:[{event_id:3,start_frame:7,contact_frame:8,end_frame:10}]
  })}:{ok:false,json:async()=>({error:'录像帧数不一致'})};
  await ctx.load(false);
  assert.equal(player.src,'/api/astra/video?media=clip&session_id=live&event_id=3');
  assert.match(element('notice').textContent,/帧数不一致.*回看/);
  assert.equal(element('transport').hidden,true);
  assert.equal(element('review-start').hidden,true);
});

test('Slow replay starts at frame zero, follows source timestamps and stops at the adopted end',async()=>{
  const {player,button,element,scheduled}=playbackPage();
  assert.equal(player.currentTime,.304);
  element('conditions').value='保留未提交草稿';
  await button.onclick();
  assert.equal(player.currentTime,0);
  assert.equal(player.playbackRate,.5);
  assert.match(button.textContent,/暂停第 2 拍/);
  player.currentTime=.52;
  player.ontimeupdate();
  assert.equal(element('time').textContent,'F8 · 0.304 s');
  player.currentTime=.68;
  player.ontimeupdate();
  assert.equal(player.currentTime,.664);
  assert.equal(player.paused,true);
  assert.equal(player.playbackRate,1.25);
  assert.match(element('replay-status').textContent,/完成.*F17/);
  assert.match(button.textContent,/回看第 2 拍/);
  assert.equal(element('conditions').value,'保留未提交草稿');
  assert.equal(scheduled.size,0);
});

test('Pause, manual seek and stale playback promises cannot restart an old swing',async()=>{
  const {player,button,element,scheduled,ctx}=playbackPage();
  await button.onclick();
  player.currentTime=.23;
  await button.onclick();
  assert.equal(player.currentTime,.23);
  assert.match(element('replay-status').textContent,/已暂停/);
  let resolve;
  player.play=()=>new Promise(done=>{resolve=done;});
  const old=button.onclick();
  vm.runInContext('jump(8)',ctx);
  resolve();
  await old;
  assert.equal(scheduled.size,0);
  assert.equal(player.playbackRate,1.25);
  assert.equal(player.currentTime,.304);
  assert.equal(element('replay-status').hidden,true);
  player.play=()=>Promise.reject(Error('blocked'));
  await button.onclick();
  assert.match(element('replay-status').textContent,/无法开始/);
  assert.equal(player.playbackRate,1.25);
});

test('Practice is independent of playback and unavailable frame ranges cannot start a replay',()=>{
  const {ctx,element,button}=playbackPage();
  Object.assign(ctx.row,{advice_active:true});
  ctx.row.coaching.focus='contact';
  vm.runInContext('positionVideo(row,{start_frame:1,contact_frame:8,end_frame:17},[])',ctx);
  assert.equal(button.hidden,true);
  assert.equal(element('practice-link').hidden,false);
  assert.match(element('practice-link').textContent,/击球位置/);
  let focused=false;
  Object.assign(element('practice-plan'),{focus(){focused=true;},scrollIntoView(){}});
  element('practice-link').onclick();
  assert.ok(focused);
  ctx.row.advice_active=false;
  vm.runInContext('positionVideo(row,{start_frame:0,contact_frame:8,end_frame:17},[])',ctx);
  assert.equal(button.hidden,false);
  assert.equal(element('practice-link').hidden,true);
});

test('Verified ownership saves a missing avatar once and updates the correct student only',async()=>{
  const {ctx,element}=page();
  vm.runInContext(readFileSync(join(__dirname,'..','static/js/growth.js'),'utf8'),ctx);
  const controls=[{},{},{dataset:{}}], selection={value:'verified'}, note={}, link={};
  const tools={isConnected:true,querySelector:q=>q==='select'?selection:q==='small'?note:link,
    querySelectorAll:()=>controls};
  const panel={appendChild(){}};
  ctx.location={origin:'http://localhost'};
  ctx.URL=URL;
  ctx.confirm=()=>true;
  ctx.document.createElement=tag=>tag==='details'?tools:{};
  for(const id of ['student-avatar','growth-avatar']){
    element(id).replaceChildren=function(img){this.photo=img};
  }
  element('student').value='p1';
  element('session').value='verified';
  ctx.rows=[{player_id:'p1',player_name:'A',session_id:'verified'},{player_id:'p2',player_name:'B',session_id:'other'}];
  vm.runInContext('sessions=rows',ctx);
  const calls=[];
  const photo={session_id:'verified',url:'/api/players/avatar?player_id=p1&v=123'};
  let match='p2';
  ctx.fetch=async (url,options)=>{
    calls.push([url,JSON.parse(options.body)]);
    return {ok:true,json:async()=>url.endsWith('avatar')?photo:{player_id:match}};
  };
  ctx.ownershipTools(panel,'p1');
  await controls[0].onclick();
  assert.equal(calls.length,1);
  assert.equal(controls[1].hidden,false);
  match='p1';
  await controls[0].onclick();
  assert.deepEqual(calls.at(-1),['/api/players/training-history/avatar',
    {player_id:'p1',session_id:'verified',only_missing:true}]);
  assert.equal(element('student-avatar').photo.src,'http://localhost'+photo.url);
  assert.equal(element('growth-avatar').photo.src,'http://localhost'+photo.url);
  assert.equal(ctx.rows[1].avatar,undefined);
  await controls[0].onclick();
  assert.equal(calls.filter(c=>c[0].endsWith('/avatar')).length,1);
  assert.match(note.textContent,/核对成功/);
  ctx.showStudentAvatar(element('student-avatar'), {player_id:'default'});
  assert.equal(element('student-avatar').hidden,true);
});

test('Avatar picker uses one row per student, fallback initials and the session change handler',()=>{
  const {ctx,element}=page();
  ctx.location={origin:'http://localhost'};
  ctx.URL=URL;
  ctx.Event=Event;
  ctx.rows=[
    {player_id:'a',player_name:'Alice',avatar:{url:'/api/players/avatar?player_id=a'},growth_recordings:2},
    {player_id:'a',player_name:'Alice',avatar:{url:'/api/players/avatar?player_id=a'},growth_recordings:2},
    {player_id:'b',player_name:'Bob',avatar:{url:'/api/players/avatar?player_id=a'},growth_recordings:1}
  ];
  vm.runInContext('sessions=rows',ctx);
  const select=element('student'),trigger=element('student-trigger'),list=element('student-list');
  const div=()=>({children:[],classList:{add(){},remove(){}},scrollIntoView(){},setAttribute(k,v){this[k]=v},
    removeAttribute(k){delete this[k]},replaceChildren(...nodes){this.children=nodes},append(...nodes){this.children.push(...nodes)}});
  ctx.document.createElement=div;
  Object.assign(trigger,div(),{focus(){}});
  Object.assign(list,div(),{hidden:true});
  let change;
  select.options=[{value:'a',selected:true,index:0},{value:'b',selected:false,index:1}];
  select.selectedIndex=0;
  select.dispatchEvent=e=>{change=e.type};
  trigger.onclick();
  assert.equal(list.children.length,2);
  const [alice,bob]=list.children;
  assert.equal(alice.children[0].children[0].src,'http://localhost/api/players/avatar?player_id=a');
  assert.equal(alice.children[2].textContent,'2 段');
  assert.equal(bob.children[0].textContent,'B');
  assert.equal(bob.children[0].children.length,0);
  bob.onclick();
  assert.equal(select.selectedIndex,1);
  assert.equal(change,'change');
  assert.equal(list.hidden,true);
});

test("analysis links use the published event ID even when queue positions differ", () => {
  const {ctx,element} = page();
  ctx.query = new URLSearchParams("event_id=0");
  assert.equal(vm.runInContext("row.event_id=0; requestedCase(query)",ctx),2);
  ctx.query = new URLSearchParams("event_id=33");
  assert.equal(vm.runInContext("current={events:[{event_id:33}]}; requestedCase(query)",ctx),1);
  ctx.query = new URLSearchParams("event_id=32");
  assert.equal(vm.runInContext("requestedCase(query)",ctx),undefined);
  assert.match(element("notice").textContent,/找不到指定动作/);
});

test('Review tasks use the same filters as the queue and hide during whole-session review', () => {
  const {ctx,element}=page();
  vm.runInContext(`current.items.push({...row,case:{case:3},priority:"reviewed"},
    {...row,case:{case:4},priority:"reviewed",reassessment:{},advice_active:false});
    current.pending=[3];renderTasks("pending")`,ctx);
  const bar=element('review-tasks');
  assert.match(bar.innerHTML,/必须复核 · 1/);
  assert.match(bar.innerHTML,/重评存疑 · 1/);
  assert.match(bar.innerHTML,/aria-pressed="true">待重评 · 1/);
  assert.equal(vm.runInContext('current.items.find(r=>matchesQueue(r,"pending")).case.case',ctx),3);
  vm.runInContext('current.manual=true;renderTasks("all")',ctx);
  assert.equal(bar.hidden,true);
});

test('A candidate contact, manual decision, confirmed contact and signed score are distinct', () => {
  const {ctx,element}=page();
  vm.runInContext(`row.human={action:"confirm"};current.events=[{contact_frame:17},{human_contact_review:"confirmed"}];overview()`,ctx);
  assert.match(element('summary').innerHTML,/确认触球 1 拍/);
  assert.match(element('summary').innerHTML,/人工签署评分 0 拍/);
  vm.runInContext('current.events[1].human_practice_score={status:"coach_confirmed"};overview()',ctx);
  assert.match(element('summary').innerHTML,/人工签署评分 1 拍/);
});

test("未提交的复核按学员、拍次和版本恢复，不替教练确认喂球条件", () => {
  const {ctx,element}=page(), cache=new Map();
  Object.assign(ctx,{window:{sessionStorage:{getItem:k=>cache.get(k),setItem:(k,v)=>cache.set(k,v),removeItem:k=>cache.delete(k)}}});
  ctx.document.createElement=()=>({append(...children){this.children=children;}});
  element("student").value="player";element("session").value="abc";
  function draft(version){
    const controls={};
    for(const [id,type,value] of [["note","textarea",""],["valid","checkbox",true],["same","checkbox",false],
                                    ["target","select-one",""],["follow-up","select-one","pending"]]){
      controls[id]={id,type,value,checked:value,addEventListener(n,handler){this[n]=handler;}};
    }
    const container={querySelectorAll:()=>Object.values(controls),append(n){this.note=n;},prepend(n){this.old=n;},closest(){return null;}};
    ctx.keepDraft(container,"feedback",version);
    return {container,...controls};
  }
  const original=draft("r1");
  original.note.value="左侧有遮挡";
  original.valid.checked=false;original.same.checked=true;
  original.target.value="prior";original["follow-up"].value="complete";original.note.input();
  assert.equal(cache.size,1);
  vm.runInContext("selected=3",ctx);
  assert.equal(draft("r1").note.value,"");
  vm.runInContext("selected=2",ctx);
  const restored=draft("r1");
  assert.equal(restored.note.value,"左侧有遮挡");
  assert.equal(restored.valid.checked,false);
  assert.equal(restored.same.checked,false);
  assert.equal(restored.target.value,"");
  assert.equal(restored["follow-up"].value,"pending");
  const changed=draft("r2");
  assert.equal(changed.note.value,"");
  assert.match(changed.container.old.children[1].textContent,/左侧有遮挡/);
  element("student").value="another";
  assert.equal(draft("r1").note.value,"");
  restored.container.clearDraft();
  assert.equal(cache.size,0);
});

test("待办与复测只渲染转义文字，历史练习只带入同动作的文字",()=>{
  const {ctx}=page();
  vm.runInContext(readFileSync(join(__dirname,'..','static/js/growth.js'),'utf8'),ctx);
  const markup=ctx.taskLine({kind:"practice",source:"manual",player_id:"owner",session_id:"raw&case=7",
      positions:[3],stroke:"Forehand",focus:"contact",drill:"<img src=x>",ready:1,timestamp:1},
      {player_id:"owner",player_name:"<b>student</b>"});
  assert.doesNotMatch(markup,/<img|<b>student/);
  assert.match(markup,/raw%26case%3D7&amp;case=3/);
  assert.match(markup,/记录复测/);
  const pending=ctx.taskLine({kind:"signed_missing",session_id:"s",positions:[],timestamp:1,
    contacts:4,grades:2,player_id:"owner"},{player_name:"学员"});
  assert.match(pending,/待核触球 4 拍 · 待补评分 2 拍/);
  assert.match(pending,/&amp;view=editor/);
  assert.match(pending,/核对触球 →/);
  const targets=ctx.targetFields([{reason:"标定不同<script>",session_id:"b"}],"manual");
  assert.match(targets,/标定不同&lt;script&gt;/);
  assert.doesNotMatch(targets,/type="submit"/);
  vm.runInContext('current={source:"manual",practice:{plans:[],signed:[{event_id:1,stroke:"Forehand",ratings:{contact:4}}],previous_drills:{8:{stroke:"Forehand",focus:"contact",drill:"原练习"}}}}',ctx);
  assert.match(ctx.signedView({event_id:1,source_event_id:8,stroke_type:"Forehand"}),/沿用原练习文字/);
  assert.doesNotMatch(ctx.signedView({event_id:1,source_event_id:7,stroke_type:"Forehand"}),/沿用原练习文字/);
});

test("缺少实测时间时，按动作核对表显示缺口，不填零误差",()=>{
  const {ctx}=page();
  vm.runInContext(readFileSync(join(__dirname,'..','static/js/growth.js'),'utf8'),ctx);
  const row={stroke:"Forehand", reference:2,predicted:3,missed:1,extra:2,different:0,confirmed:1,
             uncertain:1,timed:0,mean_error_ms:null};
  const text=ctx.coverageMarkup({pending:1,skipped:0,groups:[{method:"assisted",recordings:1,excluded:1,rows:[row]}]});
  assert.match(text,/模型辅助复核/);
  assert.match(text,/1 \/ 2/);
  assert.match(text,/独立准确率尚未验证/);
  assert.doesNotMatch(text,/0 ms|undefined/);
  const legacy=ctx.coverageMarkup({pending:0,skipped:1,skip_reasons:{unverified:1},
    groups:[{legacy:true,unidentified:1,method:"assisted",recordings:1,excluded:1,rows:[{...row,unreviewed:1}]}]});
  assert.match(legacy,/旧版存档/);
  assert.match(legacy,/待核对 1 拍/);
  assert.match(legacy,/1 份缺少原片摘要/);
  assert.match(legacy,/核验未通过 1/);
});
