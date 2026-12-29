const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const script = fs.readFileSync('mirror_calibration.html', 'utf8').split('<script>')[1].split('</script>')[0];

async function editor({historical=false, search='?context_id=clipA'}={}) {
  const nodes = {}, images = [], calls = [];
  const noop = () => {};
  const canvas = new Proxy({}, {get: () => noop});
  const element = () => ({
    style:{}, classList:{add:noop, remove:noop}, getContext:()=>canvas,
    addEventListener:noop, replaceChildren:noop, appendChild:noop
  });
  const info = {
    width:320, height:180, total_frames:4, historical, source_sha256:'1234567890',
    current_config:{stream_id:'court01',polygon:[[0,0],[1,0],[1,1],[0,1]]}
  };
  const page = vm.createContext({
    window:{addEventListener:noop}, location:{pathname:'/mirror-calibration', search},
    document:{getElementById:id=>nodes[id] ??= element(), createElement:element},
    Image:class {constructor(){images.push(this); this.naturalWidth=320; this.naturalHeight=180;}},
    URLSearchParams, Option:class {}, localStorage:{setItem:noop}, setTimeout:noop,
    fetch:async (path, options) => {
      calls.push({path,...options});
      const data = path.startsWith('/api/info?') ? info :
        path==='/api/config' ? {token:'local'} : {success:true, ...info.current_config};
      return {ok:true, json:async()=>data};
    }
  });
  vm.runInContext(script, page);
  await page.window.onload();
  return {page, nodes, images, calls};
}

test('Mirror editor ignores late frames and saves only the bound camera and original', async () => {
  const {page,nodes,images,calls} = await editor();
  assert.equal(calls[0].path, '/api/info?context_id=clipA');
  assert.equal(nodes.streamSelector.disabled,true);
  await page.loadFrame(2);
  images[0].onload();
  assert.equal(nodes.btnSave.disabled,true);
  await page.saveConfig();
  assert.equal(calls.length,2);
  assert.match(images[1].src,/index=2&context_id=clipA/);
  images[1].onload();
  images[0].onerror();
  assert.equal(!!nodes.btnSave.disabled,false);
  await page.saveConfig();
  const request = calls.at(-1);
  assert.equal(request.path,'/api/save_config');
  assert.equal(request.headers['X-Control-Token'],'local');
  assert.equal(JSON.parse(request.body).context_id,'clipA');
  assert.equal(JSON.parse(request.body).stream_id,'court01');
});

test('Mirror editor blocks keyboard saves for historical, unbound and wrong-sized frames', async () => {
  for (const options of [{historical:true},{search:''},{}]) {
    const {page,nodes,images,calls} = await editor(options);
    if (options.search==='') assert.equal(calls.length,0);
    else {
      if (!options.historical) images[0].naturalWidth=640;
      images[0].onload();
    }
    await page.saveConfig();
    assert.equal(nodes.btnSave.disabled,true);
    assert.ok(calls.every(call => !call.body));
  }
});
