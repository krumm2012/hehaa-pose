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
  data.calibration.check_points=[{error_m:.02},{error_m:.073}];
  assert.match(lines(),/最大偏差 7.3 cm.*偏差仅供核对/);
  assert.match(ctx.groundStatus(data,"1280×960")[0],/尺寸不符/);
  assert.doesNotMatch(ctx.groundStatus(data,"1280×960").join(" "),/7.3/);
  assert.match(ctx.groundStatus({},null)[0],/尚未标定/);
});

test("独立检查点保留原图浮点值，允许实测零值且不会移动四个角", async()=>{
  const elements=new Map(), points=[[10,20],[310,20],[310,500],[10,500]];
  const $=id=>{
    if(!elements.has(id)) elements.set(id,{style:{},setAttribute(){},focus(){},scrollIntoView(){},append(){},replaceChildren(){}});
    return elements.get(id);
  };
  $("view").value="front";$("checks").value="[]";
  let calls=0;
  const ctx=vm.createContext({$,pointsForView:()=>points,context:{context_id:"a"},selection:()=>({}),
    document:{createElement:()=>({setAttribute(){},append(){}})},exportDocument:()=>({check_points:JSON.parse($("checks").value)}),
    draw:()=>{},saveHistory:()=>ctx.probe.clear(),request:async(path,payload)=>{
      assert.equal(path,"/api/ground/check");calls++;
      return {check_points:payload.calibration.check_points.map(p=>({...p,error_m:.025}))};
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
  assert.equal(calls,1);
  assert.deepEqual(points,[[10,20],[310,20],[310,500],[10,500]]);
});
