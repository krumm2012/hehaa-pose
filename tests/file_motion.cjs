const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const {choose,sample,wrist,linked,arm,frameAddress}=require("../static/js/file_steps.js");

test("The 3D page with no selection accepts a video before initializing any analysis",async()=>{
  const nodes=new Map(), requests=[], changes=[];
  const get=id=>{
    if(!nodes.has(id))nodes.set(id,{hidden:true,removeAttribute(){},setAttribute(){}});
    return nodes.get(id);
  };
  const page=vm.createContext({URL,document:{getElementById:get},
    location:{href:"http://localhost/static/file_motion.html",replace:href=>changes.push(href)},
    fetch:async(path,options)=>{
      requests.push(path);
      if(path==="/api/config")return {ok:true,json:async()=>({token:"current"})};
      assert.equal(options.headers["X-Control-Token"],"current");
      assert.equal(options.headers["X-Video-Suffix"],".mp4");
      return {ok:true,json:async()=>({video_id:"new.mp4"})};
    }});
  for(const script of ["video_upload","file_motion"]){
    vm.runInContext(fs.readFileSync("static/js/"+script+".js","utf8"),page);
  }
  assert.equal(get("picker").hidden,false);
  assert.deepEqual(requests,[]);
  const file=get("video-file");
  for(const invalid of [{name:"test.txt",size:1},{name:"bad.mp4",size:0},{name:"big.mov",size:2**31+1}]){
    file.files=[invalid];
    await file.onchange();
    assert.equal(get("choose-video").disabled,false);
    assert.equal(get("retry-upload").hidden,true);
    assert.match(get("upload-status").textContent,/请选择/);
  }
  assert.deepEqual(requests,[]);
  file.files=[{name:"swing.MP4",size:100}];
  await file.onchange();
  assert.deepEqual(requests,["/api/config","/api/video/upload"]);
  assert.deepEqual(changes,["/static/file_motion.html?video_id=new.mp4"]);
});

function row(i){
  return {frame_id:i,pts:i*.04,continuous:true,body:{front:{},back:{}},relative:{
    joints:{right_shoulder:[1,0,0],right_elbow:[2,0,0],right_wrist:[3,i,0]},continuous:true}};
}
test("Metric windows remain authoritative even when a protected wrist is absent",()=>{
  const f=row(4);
  f.session={joints:{right_wrist:[2,1,2]}};
  f.window={event:4,mode:"metric",joints:{right_shoulder:[1,2,3]},continuous:true};
  assert.equal(choose(f,"smart"),"window");
  assert.equal(arm(sample(f,"smart"),"right"),false);
  assert.equal(arm(sample(f,"relative"),"right"),true);
  assert.equal(sample(f,"smart").joints.right_wrist,undefined);
  assert.equal(sample(f,"stereo").kind,"missing");
  f.window.mode="relative";
  assert.equal(choose(f,"smart"),"session");
  delete f.session;
  assert.equal(choose(f,"smart"),"window");
  delete f.window;
  assert.equal(choose(f,"smart"),"relative");
});
test("Wrist trails never connect a cut, missing point, clock gap or another coordinate frame",()=>{
  const frames=[0,1,2,3].map(i=>sample(row(i),"smart"));
  const history=()=>wrist(frames,3,"right",1);
  assert.equal(history().length,4);
  for(const patch of [{group:"window:50"},{cut:true},{continuous:false},{pts:null},{frame_id:6},{joints:{}}]){
    const b=frames[2];
    frames[2]={...b,...patch};
    assert(history().length<=2);
    frames[2]=b;
  }
  frames[3].pts=null;
  assert.equal(history().length,0);
  assert.equal(linked(frames[2],frames[3],1),false);
});
test("Frame lookup uses source id and original stride across page boundaries",()=>{
  assert.deepEqual(frameAddress(720,2,360,510),{page:1,index:0});
  assert.deepEqual(frameAddress(1018,2,360,510),{page:1,index:149});
  for(const fid of [-1,1.4,719,1020,NaN])assert.throws(()=>frameAddress(fid,2,360,510));
});
test("Session estimates stay marked and do not change the independent file layer",()=>{
  const f=row(4),original=JSON.stringify(f.relative);
  f.session={joints:{left_elbow:[2,1,2]},inferred:["left_elbow"],continuous:true};
  f.session_observations={front:{left_elbow:[45,41]},back:{}};
  const result=sample(f,"session");
  assert.deepEqual(result.estimated,["left_elbow"]);
  assert.equal(result.body.front.left_elbow[0],45);
  assert.equal(JSON.stringify(f.relative),original);
  assert.deepEqual(sample(f,"relative").body,{front:{},back:{}});
});
