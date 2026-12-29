const assert=require("node:assert/strict");
const {test}=require("node:test");
const time=require("../static/js/motion_timeline.js");
const scene=require("../static/js/motion_scene.js");

function sample(){
  const frames=[1.01,1.05,1.087,1.131,2,2.045,2.081,2.12].map((pts,i)=>({
    frame_id:i<4?i+10:i+26,pts,continuous:i!==0&&i!==4,racket:i===2?{mode:"stereo"}:null,
  }));
  const events=[
    {start_frame:8,contact_frame:11,end_frame:14},
    {start_frame:29,contact_frame:31,end_frame:36}
  ];
  return {frames,events};
}

test("page slicing uses source frame ids and never invents a missing contact",()=>{
  const {frames,events:[first,second]}=sample();
  assert.deepEqual(time.extent(frames,first),[0,3]);
  assert.deepEqual(time.extent(frames,second),[4,7]);
  assert.equal(time.contact(frames,first),1);
  assert.equal(time.contact(frames,{...second,contact_frame:29}),-1);
  assert.equal(time.contact(frames,{...first,is_shadow_swing:true}),-1);
  assert.equal(time.extent(frames,{start_frame:21,end_frame:22}),null);
  assert.equal(time.nextStereo(frames,1,0,3),2);
  assert.equal(time.nextStereo(frames,3,0,3),2);
  assert.equal(time.nextStereo(frames,4,4,7),null);
});

test("match relative media PTS in both directions, not journal or frame offsets",()=>{
  const {frames,events:[a,b]}=sample();
  assert.equal(time.match(frames,1,a,b).index,5);
  assert.equal(time.match(frames,2,a,b).index,6);
  assert.equal(time.match(frames,0,a,b).index,4);
  assert.equal(time.match(frames,6,b,a).index,2);
  assert.ok(Math.abs(time.match(frames,2,a,b).drift+.001)<1e-8);
  assert.ok(Math.abs(time.delay(frames[1],frames[2])-37)<1e-8);
  frames[2].pts=1.124;
  assert.equal(time.match(frames,2,a,b).index,7);
  assert.equal(time.match(frames,1,a,a),null);
  assert.equal(time.match(frames,7,a,b),null);
});

test("racket coverage and gains are scoped to the selected shot, excluding inbound links",()=>{
  const {frames}=sample();
  frames[1]={...frames[1],before:{mode:"stereo",trail_link:true},racket:{mode:"stereo"},
             reuse_mode:"stereo",display_link:true};
  frames[2]={...frames[2],before:{mode:"anchored"},reuse_mode:"anchored",display_link:true};
  frames[3]={...frames[3],before:{mode:"hidden"},racket:{mode:"anchored"},display_link:false};
  assert.deepEqual(time.coverage(frames,1,3),{before:1,reuse:1,stereo:2,oldLinks:0,links:1});
  assert.equal(time.nextStereo(frames,3,1,3,true),2);
  assert.equal(time.nextStereo(frames,2,1,1,true),null);
  assert.equal(time.nextStereo(frames,3,1,3),1);
});

test("no matching through an invalid clock, source gap or page boundary",()=>{
  for(const change of [{continuous:false},{pts:null},{pts:1.91},{frame_id:34}]){
    const {frames,events:[a,b]}=sample();
    Object.assign(frames[6],change);
    assert.equal(time.match(frames,3,a,b),null);
    assert.equal(time.match(frames,2,a,b),null);
  }
  const {frames,events:[a,b]}=sample();
  assert.equal(time.match(frames.slice(0,5),1,a,b),null);
  frames[1].pts=null;
  assert.equal(time.match(frames,1,a,b),null);
  assert.equal(time.delay(frames[0],frames[1]),40);
});

test("preferred pose stays inside the selected event with missing landmarks",()=>{
  const {frames,events}=sample();
  assert.equal(time.preferred(frames,events,events[1]),5);
  assert.equal(time.preferred(frames,[],null),2);
  assert.equal(time.preferred([{frame_id:42}],[],null),0);
});

test("world axes use positive-down Z and preserve left and right after orbit",()=>{
  const camera=angles=>scene.projector([0,0,0],{angles,zoom:1},800,450);
  const front=camera(scene.presets.front),back=camera(scene.presets.back);
  assert.ok(front([1,0,0])[0]>400);
  assert.ok(back([1,0,0])[0]<400);
  assert.ok(front([0,0,-1])[1]<front([0,0,0])[1]);
  assert.ok(camera(scene.presets.top)([0,1,0])[1]>225);
  for(const angles of Object.values(scene.presets))assert.ok(camera(angles)([.2,.1,-1]).every(Number.isFinite));
});

test("optical path intersects the mirror and never uses an estimated joint",()=>{
  const g={centers_m:[[1,5,-3],[1,-7,-3]],mirror_normal:[0,1,0],mirror_offset_m:-1};
  const frame={joints:{right_wrist:[.7,1,-1]},estimated:[]};
  const r=scene.rayGeometry(g,frame,"right_wrist");
  assert.equal(r.bounce[1],-1);
  const dist=(p,q)=>Math.hypot(...p.map((a,i)=>a-q[i]));
  assert.ok(Math.abs(dist(r.camera,r.bounce)+dist(r.bounce,r.p)-dist(r.virtual,r.p))<1e-9);
  assert.ok(r.angle>0&&r.angle<=90);
  assert.equal(scene.rayGeometry(g,frame,"left_wrist"),null);
  frame.estimated.push("right_wrist");
  assert.equal(scene.rayGeometry(g,frame,"right_wrist"),null);
});

test("offline pose gains and arm links use the selected source interval",()=>{
  const {frames}=sample();
  for(const f of frames){
    f.pose_review={before:{arm:true,torso:4},after:{arm:true,torso:4}};
  }
  frames[2].pose_review.before={arm:false,torso:2};
  frames[5].pose_review.before={arm:false,torso:4};
  assert.deepEqual(time.poseCoverage(frames,1,5),{
    before:{skeleton:4,arm:3,links:0},after:{skeleton:5,arm:5,links:3}
  });
  assert.equal(time.nextArm(frames,1,1,3),2);
  assert.equal(time.nextArm(frames,2,1,6),5);
  assert.equal(time.nextArm(frames,5,1,6),2);
  assert.equal(time.nextArm(frames,3,3,4),null);
});

test("wrist trace stops at a gap, an estimate, a shot boundary or missing time",()=>{
  const {frames}=sample();
  frames.forEach((f,i)=>Object.assign(f,{pose_review:{after:{arm:true}},estimated:[],joints:{
    left_wrist:[i,0,0],right_wrist:[i,1,0]
  }}));
  assert.deepEqual(time.wristTrail(frames,5,0,"right"),[[5,1,0],[4,1,0]]);
  assert.deepEqual(time.wristTrail(frames,3,2,"left"),[[3,0,0],[2,0,0]]);
  frames[2].estimated=["right_wrist"];
  assert.deepEqual(time.wristTrail(frames,3,0,"right"),[[3,1,0]]);
  frames[1].pose_review.after.arm=false;
  assert.deepEqual(time.wristTrail(frames,3,0,"left"),[[3,0,0],[2,0,0]]);
  frames[3].pts=null;
  assert.deepEqual(time.wristTrail(frames,3,0,"left"),[]);
});

test("arm review compares with the frozen cascade and jumps to gap starts within the selection",()=>{
  const {frames}=sample();
  for(const [i,f] of frames.entries()){
    f.pose_review={before:{arm:false,torso:3},cascade:{arm:i===0||i===7,torso:4},
                   after:{arm:[0,1,6,7].includes(i),torso:4}};
  }
  assert.deepEqual(time.poseCoverage(frames,0,7,"cascade"),{
    before:{skeleton:8,arm:2,links:0},after:{skeleton:8,arm:4,links:2}
  });
  assert.equal(time.nextArm(frames,1,0,7,"cascade"),6);
  assert.equal(time.nextArm(frames,6,0,7,"cascade"),1);
  assert.equal(time.nextGap(frames,1,0,7),2);
  assert.equal(time.nextGap(frames,2,0,7),4);
  assert.equal(time.nextGap(frames,5,3,7),3);
  assert.equal(time.nextGap(frames,0,0,1),null);
});

test("pre-stabilization overlay preserves unchanged points and stops at any invalid observation",()=>{
  const {frames}=sample();
  for(const [i,f] of frames.entries()){
    f.joints={right_wrist:[i,0,0]};f.estimated=[];
    f.pose_review={after:{arm:i!==1}};
  }
  frames[2].pose_review.wrist_adjustment={before_m:[2,.01,0]};
  assert.deepEqual(time.wristTrail(frames,3,0,"right",true),[[3,0,0],[2,.01,0]]);
  assert.deepEqual(time.wristTrail(frames,3,0,"right"),[[3,0,0],[2,0,0]]);
});
