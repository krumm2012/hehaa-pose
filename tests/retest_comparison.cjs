const {test}=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {join}=require('node:path');
const vm=require('node:vm');

const ctx=vm.createContext({document:{addEventListener(){}}});
vm.runInContext(readFileSync(join(__dirname,'..','static/js/retest_comparison.js'),'utf8'),ctx);
const a={times:{5:2.2,6:2.24,7:2.28,8:2.32,9:2.36},hit:{start:5,contact:7,end:9}};
const b={times:{90:9.952,91:9.98,92:10,96:10.021,97:10.04,99:10.06},hit:{start:90,contact:92,end:99}};

test("双场对齐保留共同时间区间，按源时间戳匹配变帧率、缺帧和不同起点",()=>{
  const rows=ctx.comparisonFrames(a,b);
  assert.deepEqual(Array.from(rows,([x,y])=>[x.n,y.n]),[[6,90],[7,92],[8,97]]);
  assert.equal(rows[1][0].offset,0);
  assert.equal(rows[1][1].offset,0);
});
test("双场任一端缺少触球证据、时间倒退或者缺少边界时不构造帧号",()=>{
  for(const bad of [{...b,hit:{...b.hit,contact:95}},{...b,hit:{...b.hit,start:88}},
                    {...b,times:{...b.times,92:null}},{...b,times:{...b.times,91:10.02}},
                    {...b,times:{...b.times,96:10}}]){
    assert.equal(ctx.comparisonFrames(a,bad).length,0);
    assert.equal(ctx.comparisonFrames(bad,a).length,0);
  }
});
test("对照只传服务端签发的版本，不采信浏览器分数",()=>{
  const button={dataset:{pair:""},closest:key=>key==="[data-plan]"?{dataset:{plan:"p"}}:{querySelector:()=>({value:"t"})}};
  const data={source:"manual",practice:{binding:"baseline",plans:[{plan_id:"p",targets:[{session_id:"t",binding:"chosen",median:999}]}]}};
  const args=ctx.comparisonRequest(button,data,1);
  assert.deepEqual(JSON.parse(JSON.stringify(args)),{target:"t",plan_id:"p",binding:"baseline",target_binding:"chosen"});
});

test("成长记录从历史基线直接打开对照，不混用当前场次或当前拍次",()=>{
  const dataset={origin:"base",pair:"next",position:"3",revision:"v1",binding:"proof",plan:"p"};
  const request=ctx.comparisonRequest({dataset},null,99);
  assert.deepEqual(JSON.parse(JSON.stringify(request)),
    {session_id:"base",target:"next",case:3,revision_id:"v1",plan_id:"p",binding:"proof"});
  const ai=ctx.comparisonRequest({dataset:{...dataset,binding:"",plan:""}},null,99);
  assert.deepEqual(JSON.parse(JSON.stringify(ai)),{session_id:"base",target:"next",case:3,revision_id:"v1"});
});
