"use strict";

// Pair by the original presentation timestamps. Two cameras need not have the same frame rate.
function comparisonFrames(first, second) {
  function sequence({times, hit}) {
    const {start, contact, end} = hit;
    if (![start, contact, end].every(n => Number.isSafeInteger(n) && n >= 0 &&
        Number.isFinite(times[n]) && times[n] >= 0) || start > contact || contact > end) return [];
    const frames = Object.keys(times).map(Number).filter(n => Number.isSafeInteger(n) && n >= start && n <= end)
      .sort((a,b) => a-b).map(n => ({n, time:times[n], offset:times[n]-times[contact]}));
    if (!frames.every((f,i) => Number.isFinite(f.time) && (!i || f.time > frames[i-1].time))) return [];
    return frames;
  }
  const a = sequence(first), b = sequence(second);
  if (!a.length || !b.length) return [];
  const out = [];
  let j = 0;
  for (const f of a) {
    if (f.offset < b[0].offset - 1e-7 || f.offset > b[b.length-1].offset + 1e-7) continue;
    while (j+1 < b.length && Math.abs(b[j+1].offset-f.offset) < Math.abs(b[j].offset-f.offset)) j++;
    out.push([f, b[j]]);
  }
  return out;
}

function comparisonRequest(button, data, position) {
  // The open growth timeline can belong to a different baseline than the session picker.
  if (button.dataset.origin) {
    const {origin, pair, revision, position, plan, binding} = button.dataset;
    return {session_id:origin, target:pair, case:Number(position), revision_id:revision,
      plan_id:plan || undefined, binding:binding || undefined};
  }
  const planId = button.closest("[data-plan]")?.dataset.plan;
  const manual = data.source === "manual";
  const nearby = button.closest(".plan-fields");
  const target = button.dataset.pair || nearby?.querySelector("select")?.value;
  const choices = manual ? data.practice.plans.find(p => p.plan_id === planId)?.targets :
    data.practice.ai_targets?.[position];
  const choice = choices?.find(t => t.session_id === target);
  return {target, plan_id:planId, binding:data.practice.binding, target_binding:choice?.binding,
    target_revision:choice?.revision_id};
}

function compareClips(button) {
  const args = comparisonRequest(button, current, selected);
  const baselinePosition = args.case ?? selected;
  if (!args.target) return;
  const dialog = el("comparison"), status = el("comparison-status"), view = el("comparison-view");
  if (dialog.open) return;
  const sides = ["before","after"].map((key,i) => ({
    key, sid:i ? args.target : (args.session_id || sid()), media:el(key+"-clip"), selector:el(key+"-case"),
    readout:el(key+"-time"), link:el(key+"-open")
  }));
  const range = el("comparison-range"), play = el("comparison-play");
  const prev = el("comparison-prev"), next = el("comparison-next"), anchor = el("comparison-anchor");
  const controller = new AbortController();
  let pairs = [], currentIndex = 0, animation, playId = 0, playing = false;
  stopReplay();
  video.pause();
  view.hidden = true;
  status.textContent = "正在核对两场版本和原片时间…";
  el("comparison-info").textContent = "";
  dialog.showModal();
  dialog.scrollTop = 0;

  function stop() {
    ++playId;
    playing = false;
    cancelAnimationFrame(animation);
    animation = null;
    for (const side of sides) side.media.pause();
    play.textContent = "对齐慢放 · 0.5×";
  }
  function unavailable(message) {
    stop();
    view.hidden = true;
    status.textContent = message;
  }
  function show(i, seek = true) {
    currentIndex = Math.max(0, Math.min(pairs.length-1, i));
    range.value = currentIndex;
    prev.disabled = currentIndex === 0;
    next.disabled = currentIndex === pairs.length-1;
    pairs[currentIndex].forEach(({time, n, offset}, k) => {
      const side = sides[k], ms = Math.round(offset * 1000);
      if (seek) side.media.currentTime = time;
      side.readout.textContent = "F" + n + " · " + (ms === 0 ? "触球" : (ms > 0 ? "+" : "") + ms + " ms");
    });
  }
  function syncSelection() {
    stop();
    for (const side of sides) {
      side.hit = side.items[side.selector.selectedIndex];
      side.link.href = reviewUrl(side.sid, side.hit.position);
    }
    pairs = comparisonFrames(...sides);
    const noFrames = !pairs.length;
    for (const control of [play, range, prev, next, anchor]) control.disabled = noFrames;
    status.textContent = noFrames ? "该拍缺少完整、递增的原片时间戳，请换一拍或打开单场记录。" : "";
    for (const side of sides) {
      side.media.hidden = noFrames;
      side.readout.textContent = "";
    }
    if (noFrames) return;
    range.max = pairs.length-1;
    play.disabled = pairs.length < 2;
    anchor.onclick();
  }
  function move(i) { stop(); show(i); }
  anchor.onclick = () => move(pairs.findIndex(([f]) => f.offset===0));
  range.oninput = () => move(Number(range.value));
  prev.onclick = () => move(currentIndex-1);
  next.onclick = () => move(currentIndex+1);
  play.onclick = async () => {
    if (playing) { move(currentIndex); return; }
    const token = ++playId;
    playing = true;
    play.textContent = "暂停";
    status.textContent = "";
    show(0);
    try {
      for (const side of sides) side.media.playbackRate = .5;
      await Promise.all(sides.map(s => s.media.play()));
      if (token !== playId) return;
      const tick = () => {
        if (token !== playId) return;
        const t = sides[0].media.currentTime;
        let i = currentIndex;
        while (i+1 < pairs.length && pairs[i+1][0].time <= t) i++;
        if (i === pairs.length-1 || sides.some(s => s.media.ended)) {
          move(i);
          return;
        }
        if (i !== currentIndex) {
          const other = sides[1].media;
          const expected = pairs[i][1].time;
          // If either player stalled, correct by the next observed baseline interval.
          const interval = pairs[i+1][0].time - pairs[i][0].time;
          if (!other.seeking && Math.abs(other.currentTime-expected) > interval) other.currentTime = expected;
          show(i, false);
        }
        animation = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      if (token !== playId) return;
      stop();
      status.textContent = "慢放不可用，仍可按帧核对。";
    }
  };
  dialog.onclose = () => {
    controller.abort();
    stop();
    for (const side of sides) {
      side.media.onerror = null;
      side.media.onloadedmetadata = null;
      side.media.removeAttribute("src");
      side.media.load();
    }
  };

  async function loadMedia(side, data) {
    const query = "?session_id="+encodeURIComponent(side.sid);
    side.items = data[side.key];
    const row = sessions.find(s => s.session_id === side.sid);
    el(side.key+"-date").textContent = row && trainingTime(row) ?
      [dateText(trainingTime(row)), timeBasis(row)].filter(Boolean).join(" · ") : "未记录时间";
    side.selector.replaceChildren(...side.items.map(hit => new Option(
      "第 "+hit.position+" 拍 · "+frameLabel(hit.contact)+" · "+hit.rating+" / 5", hit.position)));
    if (side.key === "before" && side.items.some(h => h.position === baselinePosition)) {
      side.selector.value = baselinePosition;
    }
    side.selector.onchange = syncSelection;
    side.times = await get("/api/astra/timeline"+query, {signal:controller.signal});
    if (controller.signal.aborted) return;
    await new Promise((resolve,reject) => {
      const message = "当前浏览器无法播放原片。请打开单场记录核对。";
      side.media.onloadedmetadata = () => {
        side.media.onerror = () => unavailable(message);
        resolve();
      };
      side.media.onerror = () => reject(Error(message));
      controller.signal.addEventListener("abort", resolve, {once:true});
      side.media.src = "/api/astra/video"+query;
    });
  }
  request("practice_clips",args).then(async data => {
    if (controller.signal.aborted) return;
    el("comparison-info").textContent = [data.source==="manual" ? "教练签分" : "AI 暂评",
      side[data.stroke] || "动作", dimensions[data.focus], "喂球条件　"+data.conditions].join(" · ");
    await Promise.all(sides.map(s => loadMedia(s,data)));
    if (controller.signal.aborted) return;
    view.hidden = false;
    syncSelection();
  }).catch(error => {
    if (!controller.signal.aborted) unavailable("无法对照。" + error.message);
  });
}

document.addEventListener("click", event => {
  const button = event.target.closest?.("#practice-plan button[data-pair], #growth button[data-pair]");
  if (button) compareClips(button);
});
