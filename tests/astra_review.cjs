const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

function page() {
  const root = join(__dirname, '..');
  const nodes = new Map();
  const element = id => {
    if (!nodes.has(id)) nodes.set(id, { children: [], querySelectorAll: () => [], value: '' });
    return nodes.get(id);
  };
  const html = readFileSync(join(root, 'astra.html'), 'utf8');
  const code = readFileSync(join(root, 'static/js/astra.js'), 'utf8');
  const ctx = vm.createContext({
    document: { getElementById: element },
    fetch: () => new Promise(() => {}),
  });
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
  assert.match(view,/case=2#practice-plan/);
  assert.doesNotMatch(view,/<img>|<name>/);
  const version=ctx.versionMarkup({kind:'replay',version_id:'r',swings:[{
    position:2,frames:[0,3,5],included:true,reason:'<script>',ratings:{contact:3}
  }]});
  assert.match(version,/不计为复测/);
  assert.match(version,/F0 \/ F3 \/ F5/);
  assert.doesNotMatch(version,/当前采用|<script>/);
});
