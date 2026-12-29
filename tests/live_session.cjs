const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function panel() {
  const nodes = new Map();
  const element = id => nodes.get(id);
  const player = {options:[{value:'default'},{value:'p'},{value:'q'}], value:'default'};
  const list = {options:[], appendChild(option){ this.options.push(option); }};
  nodes.set('session-player-select', player);
  nodes.set('history-session-select', list);
  const page = vm.createContext({
    document: {getElementById:element, createElement:()=>({})},
    $:element, URL, URLSearchParams, console,
  });
  for (const file of ['session_label','swing_feed']) {
    vm.runInContext(fs.readFileSync('static/js/'+file+'.js','utf8'),page);
  }
  const location = new URL('http://localhost/?video_id=upload');
  page.window = {location, history:{replaceState(state,title,url){ location.href=url.href; }}};
  const messages = [];
  page.showToast = message => messages.push(message);
  page.state = {status:'stopped'};
  page.renderSessionSummary = () => {};
  page.renderSwingsFeed = () => {};
  const sessions = [
    {session_id:'a', player_id:'p', display_time:'昨天', source_name:'a'.repeat(32)+'.mp4', event_count:3},
    {session_id:'b', player_id:'q', display_time:'今天', source_name:'rtsp://example.invalid', event_count:2},
  ];
  const response = data => ({ok:true, json: async()=>data});
  page.api = async () => response(sessions);
  page.loadPlayers = async () => {};
  return {page, player, list, location, sessions, messages, response};
}

test('Switching recordings clears media and rejects delayed polls even after A to B to A', async () => {
  const {page, player, list, location, response} = panel();
  await page.loadSessionList();
  assert.doesNotMatch(list.options.map(s=>s.textContent).join(' '),/rtsp|[a-f]{32}/);
  const pending = [];
  page.api = () => new Promise(resolve => pending.push(data => resolve(response(data))));
  const first = page.jumpToSession('a');
  page.activeVideoPlayers.add(1);
  const second = page.jumpToSession('b');
  assert.equal(page.activeVideoPlayers.size,0);
  assert.equal(player.value,'q');
  assert.equal(location.searchParams.get('session_id'),'b');
  const third = page.jumpToSession('a');
  pending[2]({session_id:'a', events:[{event_id:1, value:12}]});
  await third;
  pending[0]({session_id:'a', events:[{event_id:1, value:1}]});
  pending[1]({session_id:'b', events:[{event_id:1, value:2}]});
  await Promise.all([first,second]);
  assert.equal(player.value,'p');
  assert.equal(page.latestRawEvents[0].value,12);
  const live = page.jumpToSession('');
  assert.equal(location.search,'?video_id=upload');
  page.handleSwingsData({session_id:'b',events:[{event_id:1,value:22}]});
  pending[3]({session_id:'a', events:[{event_id:1, value:12}]});
  await live;
  assert.equal(page.latestRawEvents[0].value,22);
  assert.equal(player.value,'q');
});

test('A stale owner change refreshes the recorded owner without overwriting it', async () => {
  const {page, player, sessions, messages, response} = panel();
  await page.loadSessionList();
  page.handleSwingsData({session_id:'a',events:[]});
  let sent;
  page.api = async (path, options) => {
    if (path==='/api/sessions') return response([{...sessions[0],player_id:'q'}]);
    sent = JSON.parse(options.body);
    throw Error('会话归属已变更');
  };
  await page.assignCurrentSessionPlayer('default');
  assert.deepEqual(sent,{session_id:'a',player_id:'default',expected_player_id:'p'});
  assert.match(messages[0],/归属已变更/);
  assert.equal(player.value,'q');
  assert.equal(player.disabled,false);
});

test('Polling reuses the last pushed feed version until the session changes', async () => {
  const {page, response} = panel();
  const headers = [];
  page.api = async (path, options) => {
    headers.push(options.headers['If-None-Match']);
    if (headers.length === 1) return {status:304, ok:false};
    return response({session_id:'b', events:[], feed_version:'second'});
  };
  page.handleSwingsData({session_id:'a', events:[{event_id:1}], feed_version:'first'});
  await page.pollSwings();
  assert.equal(page.latestRawEvents.length,1);
  await page.jumpToSession('b');
  await page.pollSwings();
  assert.deepEqual(headers, ['"first"', undefined, '"second"']);
});
