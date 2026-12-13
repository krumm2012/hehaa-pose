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

test('Only explicit signed ratings appear in live cards and both remote providers are counted', () => {
  const page=vm.createContext({});
  vm.runInContext(fs.readFileSync('static/js/swing_feed.js','utf8'),page);
  const ev={swing_quality_score:{sub_scores:{arm_extension:95}},swing_score:95};
  assert.doesNotMatch(page.reviewEvidenceHtml(ev),/95|meter|svg/);
  Object.assign(ev,{event_revision_source:"manual",human_contact_review:"confirmed",
    human_practice_score:{method:"coach_manual",status:"coach_confirmed",score:60,ratings:{
      preparation:1,positioning:2,contact:3,coordination:4,recovery:5}}});
  assert.equal(page.reviewEvidenceHtml(ev).match(/<meter /g).length,5);
  ev.human_practice_score.ratings.contact=null;
  assert.doesNotMatch(page.reviewEvidenceHtml(ev),/meter/);
  const bar=page.providerStatus([{llm_advice:{status:'ready', total_latency_ms:210}},
    {deepseek_advice:{status:'failed',reason:'evidence_rejected'}}]);
  assert.match(bar,/Astra · 已返回 1.*210 ms/);
  assert.match(bar,/DeepSeek · 已返回 0.*证据拒绝 1/);
});

test('Replay guidance separates observations, queue status and model feedback', () => {
  const page = vm.createContext({escapeHtml:s=>String(s).replaceAll('<','&lt;')});
  vm.runInContext(fs.readFileSync('static/js/swing_feed.js','utf8'), page);
  const ev = {contact_frame:232, quality_flags:{ball_contact_window_frame_ids:[229,232,235],
    ball_contact_window_frames:3,ball_contact_window_detection_frames:0,warnings:['source_end_without_settle_confirmation']},
    analysis_metrics:[{key:'arm_extension',value:0,unit:'deg_2d'},{key:'weight_transfer',value:null}],
    llm_advice:{source:'astra_sidecar', status:'skipped', reason:'session_closed'}};
  assert.match(page.localReplayHtml(ev),/F229–235.*0\/3.*仍待确认.*未确认回位/);
  assert.match(page.remoteCoachHtml(ev),/仍在排队，未发送/);
  assert.doesNotMatch(page.remoteCoachHtml(ev),/本地回看提示/);
  assert.match(page.renderEventMeasurements(ev),/0 °（二维）.*持拍肘.*—.*脚下支撑/s);
  ev.llm_advice = {status:'ready',source:'astra_sidecar',category:'review',message:'看肩髋',
    evidence_frames:[229],replay_guide:{title:'肩髋配合',action:'<动作>',check:'对照下一拍'}};
  assert.match(page.remoteCoachHtml(ev),/回看建议 · 肩髋配合.*F229.*看肩髋.*本地回看提示.*&lt;动作>.*对照下一拍/s);
});

test('Published post-session review remains available even when realtime was skipped', () => {
  const page = vm.createContext({escapeHtml:s=>s.replaceAll('<','&lt;')});
  vm.runInContext(fs.readFileSync('static/js/swing_feed.js','utf8'),page);
  const ev = {session_id:'demo',astra_case:3,llm_advice:{status:'skipped',reason:'session_closed',source:'astra_sidecar'}};
  assert.equal(page.astraReviewHtml(ev),'');
  ev.astra_coaching = {focus:'recovery',dimensions:{recovery:{observation:'回位<待看>',evidence:[243,249]},
    contact:{observation:'前挥',evidence:[232]}},drill:'小调整步',check:'准备姿势',limitation:'末帧'};
  assert.match(page.astraReviewHtml(ev),/赛后复核.*demo&amp;case=3.*回位&lt;待看>.*F243 F249.*小调整步.*准备姿势.*末帧.*前挥.*F232/s);
  assert.match(page.remoteCoachHtml(ev),/未发送。赛后复核见上方/);
  assert.equal(page.astraReviewHtml({...ev,is_shadow_swing:true}),'');
});

test('Modal opens all 14 measurements with individual prompts and distinguishes speed windows', () => {
  const page = vm.createContext({escapeHtml:String});
  vm.runInContext(fs.readFileSync('static/js/swing_feed.js','utf8'),page);
  const keys = ['hip_shoulder_separation','shoulder_turn','shoulder_turn_change','preparation_knee_flexion',
    'takeback_depth','scapular_retraction','arm_extension','contact_lateral_distance','racket_head_speed',
    'racket_max_speed','weight_transfer','balance_drift','stance','leg_drive'];
  const ev = {analysis_metrics:keys.map(key=>({key, value:1}))};
  const html = page.renderEventMeasurements(ev,true);
  assert.match(html,/event-measurements" open>.*14 项/);
  assert.equal(new Set(html.match(/<strong>[^<]+<\/strong>/g)).size,14);
  assert.match(html,/只看触球前后几帧.*整拍哪一段挥得最快/s);
  assert.doesNotMatch(html,/其他观测/);
  assert.doesNotMatch(page.renderEventMeasurements(ev),/ open>/);
});

test('Dimension confidence preserves zero, missing evidence and counts without inferring a grade', () => {
  const page = vm.createContext({escapeHtml:String});
  vm.runInContext(fs.readFileSync('static/js/swing_feed.js','utf8'),page);
  const ev = {quality_flags:{pose_frame_ratio:1,racket_frame_ratio:.8125,ball_contact_window_frames:8,ball_contact_window_detection_frames:7},
    analysis_metrics:[{key:'balance_drift',confidence:.8,value:0,sample_count:6}],
    scoring_blockers:[{label:'身体协调',dimension:'coordination',observation_keys:['kinematic_sequence','balance_drift'],
      reasons:['contact_not_confirmed'],missing_observations:['kinematic_sequence']}]};
  const html = page.dimensionEvidenceHtml(ev);
  assert.match(html,/人体 100%.*球拍 81.3%.*7\/8 帧.*缺少有效观测.*置信度 0.8 · 6 个样本/s);
  assert.doesNotMatch(html,/kinematic_sequence|80%|NaN|undefined/);
  assert.match(page.confidenceText({confidence:0}),/置信度 0/);
  for(const confidence of [null,NaN,2,-1,'0.9',false]) assert.match(page.confidenceText({confidence}),/未提供/);
  assert.match(page.confidenceText({confidence:0,source:'extended_biomechanics'}),/无置信度/);
  assert.doesNotMatch(page.dimensionEvidenceHtml({...ev,is_shadow_swing:true}),/触球待教练确认/);
  assert.equal(page.dimensionEvidenceHtml({...ev,scoring_blockers:[]}),"");
});
