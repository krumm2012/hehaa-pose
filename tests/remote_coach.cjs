const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

test('Cloud settings are independent, require valid inputs and expire after launch', async () => {
  const nodes = {}, requests = [];
  let saved;
  const node = id => nodes[id] ??= {value:'', checked:false, addEventListener(){}, classList:{toggle(){}}, focus(){}};
  const page = vm.createContext({
    document:{readyState:'loading', addEventListener(){}, getElementById:node},
    localStorage:{setItem(key,val){saved=JSON.parse(val)}},
  });
  vm.runInContext(fs.readFileSync('static/js/control_panel_core.js','utf8')+'\nthis.panelState=state;',page);
  Object.assign(page, {pollStatus:async()=>{},updateStatus(){},showToast(){},api:async(path,options)=>{
    requests.push(JSON.parse(options.body));
    return {json:async()=>({})};
  }});
  node('settings-form').reportValidity = () => true;
  page.panelState.coachProviders = {astra:true,deepseek:false};
  node('llm_coach').value = 'deepseek';
  page.syncRemoteCoach();
  assert.match(node('llm-help').textContent,/密钥/);
  await page.startAnalysis();
  assert.equal(requests.length,0);
  node('llm_coach').value = 'astra';
  node('stream_id').value = 'local_video';
  page.panelState.videoId = 'upload';
  node('mapped_stream_id').value = 'court01-main';
  page.syncRemoteCoach();
  assert.equal(node('astra-once').disabled,true);
  node('roi_enabled').checked = true;
  page.syncRemoteCoach();
  assert.equal(node('astra-once').disabled,false);
  node('astra-once').checked = true;
  await page.startAnalysis();
  assert.equal(requests[0].llm_coach,'astra');
  assert.equal(requests[0].astra_review,true);
  assert.equal(node('llm_coach').value,'off');
  assert.equal(node('astra-once').checked,false);
  assert.equal(saved.llm_coach,undefined);
  assert.equal(saved.astra_review,undefined);
  await page.startAnalysis();
  assert.equal(requests[1].llm_coach,'off');
  assert.equal(requests[1].astra_review,undefined);
});

test('The sidecar updates only the advice slot and preserves the paused player', () => {
  const slot = {};
  const card = {id:'swing-card-1',dataset:{cardHash:'{"event_id":1}'},querySelector(selector){
    assert.equal(selector,'.remote-slot');
    return slot;
  }};
  const list = {children:[card]};
  const page = vm.createContext({
    document:{getElementById:id=>id===card.id ? card : null},
    $:id=>id==='swings-feed-list'?list:null,
    escapeHtml:text=>text.replaceAll('<','&lt;'),
  });
  vm.runInContext(fs.readFileSync('static/js/swing_feed.js','utf8'),page);
  page.activeVideoPlayers.add(1);
  const update = advice=>page.renderSwingsFeed([{event_id:1,llm_advice:{source:'astra_sidecar',...advice}}]);
  update({status:'pending'});
  assert.match(slot.innerHTML,/GPT-6.3 Astra.*旁路/);
  assert.match(slot.innerHTML,/正在分析/);
  update({status:'ready',message:'<回看>',evidence_frames:[31],total_latency_ms:230});
  assert.match(slot.innerHTML,/&lt;回看/);
  assert.match(slot.innerHTML,/F31 230 ms/);
  update({status:'failed',reason:'evidence_rejected'});
  assert.match(slot.innerHTML,/未通过证据核查，保留本地结果/);
  assert.match(page.remoteCoachHtml({deepseek_advice:{status:'pending'}}),/DeepSeek/);
});
