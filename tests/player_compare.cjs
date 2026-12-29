const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../static/js/player_compare.js"), "utf8");

function page(elements = {}, fetch) {
  const document = {
    getElementById: id => elements[id],
    createElement: () => ({get innerHTML() { return this.textContent; }}),
  };
  const context = vm.createContext({document, fetch, URLSearchParams, AbortController});
  const run = script => vm.runInContext(script, context);
  run(source);
  return run;
}

test("repeated preset references never manufacture extra video slots or peak measurements", () => {
  const run = page();
  run(`const a = {session_id: "s", event_id: 0};
       const b = {session_id: "s", event_id: 1, racket_max_speed_px_s: 10};
       globalProfileData = {forehand: {swings: [a], video_presets: {timeline_4: [a,a,a,a]}}};`);
  assert.equal(run('buildDefaultGlobalSlots("forehand", "timeline_4").length'), 1);
  run("globalProfileData.forehand.swings.push(b)");
  assert.equal(run('buildDefaultGlobalSlots("forehand", "timeline_4").length'), 2);
  assert.equal(run('buildDefaultGlobalSlots("forehand", "best_worst_4").map(s=>s.eventId).join()'), "1");
});

test("clip timing requires the encoded frame index and the same contact annotation", () => {
  const run = page();
  run("const timing = {fps:30, frame_count:40, contact_frame:0, contact_index:6}");
  assert.match(run("clipAttributes({contact_frame:0,clip_timing:timing})"), /data-contact-sec="0.2"/);
  assert.equal(run("clipAttributes({contact_frame:0})"), "");
  assert.doesNotMatch(run("clipAttributes({contact_frame:1,clip_timing:timing})"), /contact-sec/);
  assert.doesNotMatch(run("clipAttributes({contact_frame:0,clip_timing:{...timing,contact_index:40}})"), /contact-sec/);
});

test("synchronized clips share the same lead even when a clip starts near contact", () => {
  const clip = contactSec => ({dataset:{contactSec}, pause(){}, play(){return Promise.resolve();}});
  const a = clip("0.25"), b = clip("2");
  const run = page({"cmp-video-A":a, "cmp-video-B":b});
  run("syncClips(false,0.25)");
  assert.deepEqual([a.currentTime,b.currentTime,b.playbackRate],[0,1.75,0.25]);
  run("syncClips(false,0)");
  assert.deepEqual([a.currentTime,b.currentTime],[0.25,2]);
  delete a.dataset.contactSec;
  run("syncClips(false,0.5)");
  assert.deepEqual([a.currentTime,b.currentTime],[0,0]);
});

test("partial radar shows only measured axes including actual zero", () => {
  const run = page();
  const mark = run('radarShape({arm_extension:0}, (i,r)=>[i,r].join(","), "#fff","none")');
  assert.match(mark, /<circle .*cy="0"/);
  assert.doesNotMatch(mark, /polygon/);
  assert.equal(run('radarShape({},()=>"", "#fff","none")'), "");
});

test("A/B forwards all active filters and offers a single review when only one session matches", async () => {
  const body = {};
  const elements = {"player-compare-body":body, "compare-days-select":{value:"7"},
    "compare-stroke-select":{value:"single_handed_backhand"}};
  let query;
  const run = page(elements, async url => {
    query = new URL(url,"http://localhost").searchParams;
    return {ok:true,json:async()=>({player:{player_id:"p"},sessions:[
      {session_id:"only",display_time:"2026-11-25",matched_swings:1}]})};
  });
  await run('dedupEnabled=false; profileController=new AbortController(); loadPlayerComparison(document.getElementById("player-compare-body"),0,"p")');
  assert.deepEqual(Object.fromEntries(query), {player_id:"p",stroke_type:"single_handed_backhand",dedup:"0",days:"7"});
  assert.match(body.innerHTML,/astra\?session_id=only/);
  assert.doesNotMatch(body.innerHTML,/cmp-session-a/);
});
