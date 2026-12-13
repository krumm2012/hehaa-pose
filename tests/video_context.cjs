const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const fs=require('node:fs');

function makePage(){
  const nodes=new Map();
  const $=id=>{
    if(!nodes.has(id))nodes.set(id,{value:'',options:[],replaceChildren(...list){this.options=list},add(o){this.options.push(o)}});
    return nodes.get(id);
  };
  const state={uploadGeneration:1},calls=[];
  const page=vm.createContext({$,state,roiEditorState:{active:false},
    Option:class{constructor(text,value){this.textContent=text;this.value=value}},
    refreshPreview:async()=>calls.push(state.videoProfile?.key),updateStreamMeta:()=>{},
    window:{confirm:()=>true}});
  vm.runInContext(fs.readFileSync('static/js/video_context.js','utf8'),page);
  page.initVideoContext();
  page.populateVideoPlayers([{player_id:'p',display_name:'Student'}]);
  $('video-player').value='default';
  return {page,$,state,calls};
}

test('History changes clear prior confirmation; stale responses cannot replace a new upload',async()=>{
  const {page,$,state,calls}=makePage();
  let release;
  page.api=()=>new Promise(resolve=>{release=resolve});
  const slow=page.matchUpload('old','old');
  state.uploadGeneration++;
  const profile={key:'aligned',stream_id:'court01-main',aligned:123};
  page.api=async()=>({json:async()=>({profiles:[profile],suggested:profile.key})});
  await page.matchUpload('new','new');
  release({json:async()=>({profiles:[],player_id:'p'})});
  await slow;
  assert.deepEqual(calls,['aligned']);
  assert.equal($('mapped_stream_id').value,'court01-main');
  assert.equal($('video-player').value,'default');
  $('history-confirm').checked=true;
  $('history-profile').value='';
  await page.applyVideoProfile();
  assert.equal(state.videoProfile,null);
  assert.equal($('history-confirm').checked,false);
});

test('Face suggestion requires explicit acceptance and never rewrites the historical selector',async()=>{
  const {page,$}=makePage();
  $('session-player-select').value='another';
  page.api=async()=>({json:async()=>({player_id:'p'})});
  await $('face-match').onclick();
  assert.equal($('video-player').value,'default');
  $('accept-match').onclick();
  assert.equal($('video-player').value,'p');
  assert.equal($('session-player-select').value,'another');
});

function uploadPage(){
  const {page,$,state}=makePage();
  Object.assign(page,{
    location:{search:''},AbortController, TypeError, updateStreamMeta(){},
    matchUpload:async(id,name)=>{state.matched={id,name}}
  });
  Object.assign($('video-upload-status'),{removeAttribute(){},setAttribute(){}});
  $('preview-loading').classList={remove(){}};
  $('local_video_file').files=[{name:'15.19.MP4',size:6793642}];
  state.token='old';
  page.initVideoContext();
  return {page,$,state};
}

test('Local upload refreshes the service token and retries only an explicit rejection once',async()=>{
  const {page,$,state}=uploadPage();
  let reads=0;
  const attempts=[];
  page.api=async(path,options)=>{
    if(path==='/api/config')return {json:async()=>({token:'new'+ ++reads})};
    attempts.push([path,state.token,options.headers['X-Video-Suffix']]);
    if(attempts.length===1)throw Object.assign(new Error('expired'),{status:403});
    return {json:async()=>({video_id:'ok'})};
  };
  await $('local_video_file').onchange();
  assert.deepEqual(attempts,[['/api/video/upload','new1','.mp4'],['/api/video/upload','new2','.mp4']]);
  assert.equal(state.matched.id,'ok');
  assert.equal($('retry-upload').hidden,true);
});

test('Interrupted uploads keep the file for manual retry; later preview failure does not trigger a reupload',async()=>{
  const {page,$}=uploadPage();
  const uploads=[];
  page.api=async(path,options)=>{
    if(path==='/api/config')return {json:async()=>({token:'new'})};
    uploads.push(options.body);
    if(uploads.length===1)throw new TypeError('Failed to fetch');
    return {json:async()=>({video_id:'received'})};
  };
  await $('local_video_file').onchange();
  assert.equal(uploads.length,1);
  assert.equal($('retry-upload').hidden,false);
  assert.match($('video-upload-status').textContent,/连接中断/);
  page.matchUpload=async()=>{throw new Error('preview')};
  await $('retry-upload').onclick();
  assert.equal(uploads.length,2);
  assert.equal(uploads[0],uploads[1]);
  assert.equal($('retry-upload').hidden,true);
  assert.match($('video-upload-status').textContent,/已上传/);
});

test('Changing a video cancels its outstanding upload and ignores late results',async()=>{
  const {page,$,state}=uploadPage();
  let finish,signal;
  const started=new Promise(resolve=>{
    page.api=async(path,options)=>{
      if(path==='/api/config')return {json:async()=>({token:'current'})};
      if(options.body.name==='new.mp4')return {json:async()=>({video_id:'new'})};
      signal=options.signal;
      return new Promise(done=>{finish=done;resolve()});
    };
  });
  const old=$('local_video_file').onchange();
  await started;
  $('local_video_file').files=[{name:'new.mp4',size:1000}];
  await $('local_video_file').onchange();
  assert.equal(signal.aborted,true);
  finish({json:async()=>({video_id:'old'})});
  await old;
  assert.equal(state.matched.id,'new');
});
