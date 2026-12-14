const {test}=require("node:test");
const assert=require("node:assert/strict");
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const vm=require("node:vm");
const script=name=>readFileSync(join(__dirname,"..","static/js",name+".js"),"utf8");

test("地面精度与是否绑定机位分开呈现，尺寸不符不沿用误差",()=>{
  const ctx=vm.createContext({});
  vm.runInContext(script("calibration_status"),ctx);
  const data={application:{profile_id:"deadbeef0000"},calibration:{image_size:[640,480],check_points:[],views:{back:{}}}};
  const lines=()=>ctx.groundStatus(data,"640×480").join(" ");
  assert.match(lines(),/精度未验证.*机位共享.*deadbeef.*镜中对应待核对/);
  assert.match(lines(),/待核对.*宽长待实测.*机位待核对/);
  Object.assign(data.calibration,{dimensions_measured:true,camera_geometry_confirmed:true});
  assert.match(lines(),/正面标定已确认.*无独立检查点.*精度未验证.*镜中对应待核对/);
  data.projection_audit={reason:"projection_model_inconsistent"};
  assert.match(lines(),/正面标定已确认.*相机模型与四角不符，暂停拍速换算/);
  assert.match(ctx.groundStatus({calibration_unavailable_reason:"原片不同"},null).join(" "),/未应用共享标定.*原片不同/);
  data.calibration.check_points=[{error_m:.02},{error_m:.073}];
  assert.match(lines(),/最大偏差 7.3 cm.*偏差仅供核对/);
  assert.match(ctx.groundStatus(data,"1280×960")[0],/尺寸不符/);
  assert.doesNotMatch(ctx.groundStatus(data,"1280×960").join(" "),/7.3/);
  assert.match(ctx.groundStatus({},null)[0],/尚未标定/);
});

test("历史机位状态请求携带当前历史版本，切换实时输入不携带旧版本",async()=>{
  const inputs=new Map(), calls=[];
  const $=id=>{if(!inputs.has(id)) inputs.set(id,{setAttribute(){},removeAttribute(){}});return inputs.get(id);};
  const ctx=vm.createContext({$,CUSTOM_STREAM_ID:"custom_stream",selectedStream:()=>({}),
    state:{videoProfile:{key:"historical"},videoId:"a.mp4"},
    api:async(path,options)=>{calls.push([path,JSON.parse(options.body)]);return {json:async()=>({})};}});
  vm.runInContext(script("calibration_status")+"\nthis.panel=calibrationPanel",ctx);
  $("stream_id").value="local_video";
  $("mapped_stream_id").value="camera";
  await ctx.panel.update();
  assert.equal(calls[0][0],"/api/ground/info");
  assert.equal(calls[0][1].history_key,"historical");
  $("stream_id").value="camera";
  await ctx.panel.update();
  assert.ok(!("history_key" in calls[1][1]));
});

test("独立检查点保留原图浮点值，允许实测零值且不会移动四个角", async()=>{
  const elements=new Map(), points=[[10,20],[310,20],[310,500],[10,500]];
  const $=id=>{
    if(!elements.has(id)) elements.set(id,{style:{},setAttribute(){},focus(){},scrollIntoView(){},append(){},replaceChildren(){}});
    return elements.get(id);
  };
  $("view").value="front";$("checks").value="[]";
  let calls=0;
  const ctx=vm.createContext({$,draft:{front:points},pointsForView:()=>points,context:{context_id:"a"},selection:()=>({}),
    document:{createElement:()=>({setAttribute(){},append(){}})},exportDocument:()=>({check_points:JSON.parse($("checks").value)}),
    draw:()=>{},saveHistory:()=>ctx.probe.clear(),request:async(path,payload)=>{
      assert.equal(path,"/api/ground/check");calls++;
      return {check_points:payload.calibration.check_points.map(p=>({...p,error_m:.025})),
        projection_audit:{reason:"projection_model_inconsistent",camera_height_m:3.1,max_reprojection_px:32.96,tolerance_px:1}};
    }});
  vm.runInContext(script("ground_checks")+"\nthis.probe=groundChecks",ctx);
  ctx.probe.bind();$("pick-check").onclick();
  assert.equal(ctx.probe.select([10,20]),true);
  assert.equal($("add-check").disabled,true);
  assert.equal(ctx.probe.select([60.125,120.5]),true);
  $("check-ab").valueAsNumber=0;$("check-ad").valueAsNumber=1.23;
  $("add-check").onclick();
  assert.deepEqual(JSON.parse($("checks").value),[{image:[60.125,120.5],view:"front",world_m:[0,1.23]}]);
  assert.equal(ctx.probe.select([60,82]),false);
  await $("check-now").onclick();
  const g=new Proxy({canvas:{width:640}},{get:(obj,p)=>obj[p]||(()=>{})});
  ctx.probe.render(g);
  assert.match($("check-status").textContent,/最大偏差 2.5 cm/);
  assert.match($("projection-status").textContent,/暂停换算 km\/h.*3.1 m.*33.0 px/);
  $("checks").value="[]";
  await $("projection-check").onclick();
  assert.match($("projection-status").textContent,/暂停换算 km\/h/);
  ctx.probe.clear();
  assert.doesNotMatch($("projection-status").textContent,/33.0 px/);
  assert.equal(calls,2);
  assert.deepEqual(points,[[10,20],[310,20],[310,500],[10,500]]);
});
