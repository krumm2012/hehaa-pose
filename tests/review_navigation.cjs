const {test}=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {join}=require('node:path');
const vm=require('node:vm');
const ctx=vm.createContext({});
vm.runInContext(readFileSync(join(__dirname,'..','static/js/review_navigation.js'),'utf8'),ctx);

function inspect({valid=true,needs=false,contact='unreviewed',stroke='Forehand',signed=false}={}){
  const fields={valid_hit:{checked:valid},needs_review:{checked:needs},contact_review:{value:contact},
    actual_stroke_type:{value:stroke},practice_confirmed:{checked:signed}};
  const rating={dataset:{rating:"contact"},value:""};
  const record=JSON.stringify(fields);
  const stops=ctx.reviewStops({querySelector:k=>fields[k.split('"')[1]],
    querySelectorAll:()=>[{value:"",dataset:{coach:"suggestion"}},rating]});
  assert.equal(JSON.stringify(fields),record);
  return {stops,fields,rating};
}

test('整段导航区分待核、存疑与排除的击球，跳转不勾选审核',()=>{
  const a=inspect({needs:true});
  assert.equal(a.stops.review,a.fields.needs_review);
  assert.equal(a.stops.contact,a.fields.contact_review);
  assert.deepEqual(Object.keys(inspect({contact:'uncertain'}).stops),['uncertain']);
  assert.deepEqual(Object.keys(inspect({valid:false}).stops),[]);
  assert.deepEqual(Object.keys(inspect({valid:false,needs:true}).stops),['review']);
});
test('仅提示证据条件已满足的未签分动作，跳过可选的教练建议',()=>{
  const b=inspect({contact:'confirmed'});
  assert.equal(b.stops.grade,b.rating);
  assert.deepEqual(Object.keys(inspect({contact:'confirmed',signed:true}).stops),[]);
  assert.deepEqual(Object.keys(inspect({contact:'confirmed',stroke:'Unclear'}).stops),['review']);
  assert.deepEqual(Object.keys(inspect({contact:'confirmed',needs:true}).stops),['review']);
});
