/* Same-frame stereo preview. Keep independent of the ROI JPEG and the coach. */
"use strict";
const Live3D = (() => {
  const reasons = {
    waiting:"等待本场首帧", inactive:"分析已停止", unavailable:"预览暂不可用", stale:"预览已过期",
    source_mismatch:"源帧不匹配", size_mismatch:"画幅与标定不一致", invalid_calibration:"机位快照校验失败",
    no_calibration:"缺少适用的镜面标定", no_views:"双视角观测不足", outside_mirror:"超出镜面范围或位于遮挡区",
    anchor_conflict:"两视角回投不一致", mirror_jump:"镜中躯干位置突变", torso_conflict:"躯干配对证据不足",
    invalid_observation:"关节点数据不可用", missing_pair:"缺少同帧配对", missing_parent:"上游关节缺失",
    arm_jump:"肘腕同时跳变", bone_outlier:"肢段长度异常", reprojection:"回投偏差过大",
    height:"高度异常", invalid_geometry:"视线交会不可靠"
  };
  function arm(frame, side) {
    if (!frame?.joints || frame.reason) return "—";
    for (const [joint, name] of [["shoulder","肩"],["elbow","肘"],["wrist","腕"]]) {
      const key = side+"_"+joint;
      if (!frame.joints[key]) return name+"隐藏 · "+(reasons[frame.rejections?.[key]] || "观测不足");
    }
    return "肩、肘、腕可见";
  }
  function clock(source) {
    if (source?.basis === "media_pts" && source.quality === "reported" && Number.isFinite(source.timestamp_seconds)) {
      return source.timestamp_seconds.toFixed(3)+" s · 源 PTS";
    }
    return source?.basis === "nominal_fps" ? "标称帧率估时 · 仅同帧" : "无连续源时间 · 仅同帧";
  }
  function accept(packet, id, previous, now) {
    if (packet?.state !== "live" || packet.session_id !== id || packet.schema !== "tennis.live-3d.v1" ||
        !Number.isInteger(packet.frame_id) || packet.frame_id < 0 || packet.frame_id < previous ||
        !Number.isFinite(packet.captured_at_ms) || !Number.isFinite(packet.max_age_ms)) return false;
    const age = now - packet.captured_at_ms;
    return age >= 0 && age <= packet.max_age_ms;
  }

  function mount(root) {
    root.classList.add("live3d");
    root.innerHTML = `
      <div class="live3d-top">
        <div><h2>实时三维骨架</h2><p>镜面虚拟双目 · 仅显示同帧双目配对</p></div>
        <div class="live3d-views" role="group" aria-label="三维视角">
          <button type="button" data-view="oblique" aria-pressed="true">斜视</button>
          <button type="button" data-view="front" aria-pressed="false">正面</button>
          <button type="button" data-view="right" aria-pressed="false">侧面</button>
          <button type="button" data-view="top" aria-pressed="false">俯视</button>
        </div>
      </div>
      <div class="live3d-body">
        <div class="live3d-stage">
          <canvas aria-label="三维骨架，可拖动旋转"></canvas>
          <span data-field="frame"></span><span data-field="message"></span>
          <small>拖动旋转</small>
        </div>
        <div class="live3d-diagnostics">
          <strong data-field="quality"></strong>
          <dl>
            <div><dt class="live3d-left">左臂</dt><dd data-field="left"></dd></div>
            <div><dt class="live3d-right">右臂</dt><dd data-field="right"></dd></div>
            <div><dt title="双肩、双髋、双膝可配对点的回投偏差中位数">肩髋膝回投</dt><dd data-field="error"></dd></div>
            <div><dt>源时间</dt><dd data-field="time"></dd></div>
            <div><dt title="本机读帧至浏览器绘制，不含相机采集与屏幕刷新">预览延迟</dt><dd data-field="age"></dd></div>
            <div><dt title="仅统计预览，页面从本次打开画面开始计数">后台 / 页面略过</dt><dd data-field="skip"></dd></div>
          </dl>
          <p>不补齐遮挡关节。三维位置仅供观察，不参与评分与语音指导。</p>
        </div>
      </div>`;
    const canvas = root.querySelector("canvas");
    const fields = Object.fromEntries([...root.querySelectorAll("[data-field]")].map(e=>[e.dataset.field,e]));
    const views = [...root.querySelectorAll("[data-view]")];
    let angles = [...MotionScene.presets.oblique], frame = null, drag;
    function draw() {
      if (!frame || !canvas.clientWidth) return;
      const f = {joints:frame.joints,estimated:[],head_marker:frame.head_marker};
      const view = {angles,center:MotionScene.center([f]),zoom:1,only:true};
      MotionScene.draw(canvas,{meta:{geometry:{}},frames:[f]},0,view);
    }
    function setView(name) {
      for (const button of views) button.setAttribute("aria-pressed", String(button.dataset.view === name));
      if (name) angles = [...MotionScene.presets[name]];
      draw();
    }
    for (const button of views) button.onclick = () => setView(button.dataset.view);
    canvas.onpointerdown = event => {
      canvas.setPointerCapture(event.pointerId);
      drag = [event.clientX,event.clientY,...angles];
    };
    canvas.onpointermove = event => {
      if (!drag) return;
      angles = [drag[2]+(event.clientX-drag[0])*.012,
                Math.min(Math.PI/2,Math.max(-.4,drag[3]+(event.clientY-drag[1])*.009))];
      setView(null);
    };
    canvas.onlostpointercapture = () => { drag = null; };
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(draw).observe(canvas);
    function show(packet, state="waiting", now=Date.now(), skipped=0) {
      const visible = packet?.joints && !packet.reason && Object.keys(packet.joints).length > 0;
      frame = visible ? packet : null;
      canvas.hidden = !frame;
      fields.frame.textContent = packet ? "F"+packet.frame_id : "";
      fields.message.textContent = frame ? "" : reasons[packet?.reason || state] || "观测不足";
      fields.quality.textContent = frame ? Object.keys(packet.joints).length+" 个双目关节" : "暂无可靠三维";
      for (const side of ["left","right"]) fields[side].textContent = arm(frame, side);
      fields.error.textContent = Number.isFinite(packet?.anchor_px) ? packet.anchor_px.toFixed(1)+" px" : "—";
      fields.time.textContent = packet ? clock(packet.source_time) : "—";
      fields.age.textContent = Number.isFinite(packet?.captured_at_ms) ? Math.max(0,now-packet.captured_at_ms)+" ms" : "—";
      fields.skip.textContent = packet?.stats ? packet.stats.skipped+" / "+skipped+" 帧" : "—";
      draw();
    }
    show(null);
    return {show};
  }

  function connect(doc) {
    const byId = id => doc.getElementById(id);
    const root = byId("live-3d-card"), dual = byId("algo2_dual_view"), toggle = byId("live_3d_preview");
    if (!root || !dual || !toggle) return null;
    if (typeof MotionScene === "undefined") {
      toggle.disabled = true;
      byId("live-3d-hint").textContent = "三维渲染器未载入，仍可进行二维分析。";
      return null;
    }
    let session = "", active = "", last = -1, timer, expiry, request, view, running = false;
    let processed = 0, skipped = 0;
    function settings() {
      toggle.disabled = running || !dual.checked;
      if (!dual.checked && !running) toggle.checked = false;
      byId("live-3d-hint").textContent = running
        ? (session ? "本场三维预览已开启。" : "本场三维预览已关闭。")
        : !dual.checked ? "先开启双视角，再选择三维预览。"
          : "启动分析后在主画面显示。需绑定已标定机位。";
    }
    dual.addEventListener("change", settings);
    async function poll(id) {
      const current = new AbortController();
      request = current;
      const timeout = setTimeout(()=>current.abort(), 800);
      let delay = 10;
      try {
        const headers = last < 0 ? {} : {"X-Live-3D-After":String(last)};
        const response = await fetch("/api/live-3d", {cache:"no-store", headers, signal:current.signal});
        if (!response.ok) throw new Error("preview");
        const packet = await response.json();
        if (request !== current || id !== active) return;
        const now = Date.now();
        if (!accept(packet, id, last, now)) {
          delay = 120;
          view.show(null, packet.state === "live" ? "stale" : packet.state);
        } else if (packet.frame_id > last) {
          last = packet.frame_id;
          if (processed) skipped += Math.max(0,packet.stats.processed-processed-1);
          processed = packet.stats.processed;
          clearTimeout(expiry);
          view.show(packet, "live", now, skipped);
          expiry = setTimeout(()=>view.show(null, "stale"), packet.captured_at_ms+packet.max_age_ms-now);
        }
      } catch (_) {
        if (request === current) view.show(null, "unavailable");
        delay = 300;
      } finally {
        clearTimeout(timeout);
        if (request === current && id === active) timer = setTimeout(()=>poll(id), delay);
      }
    }
    function sync() {
      const id = doc.hidden ? "" : session;
      if (id === active) return;
      clearTimeout(timer);
      clearTimeout(expiry);
      if (request) request.abort();
      request = null;
      last = -1;
      processed = skipped = 0;
      active = id;
      root.hidden = !id;
      if (!view) view = mount(root);
      view.show(null);
      if (id) poll(id);
    }
    doc.addEventListener("visibilitychange", sync);
    function status(data) {
      const artifacts = data.artifacts || {};
      running = data.state === "running" || data.state === "stopping";
      session = data.state === "running" && (artifacts.live_3d_enabled || artifacts.live_3d_path)
        ? artifacts.session_id || "" : "";
      settings();
      sync();
    }
    return {status,settings};
  }
  return {arm,clock,accept,mount,connect};
})();
if (typeof module !== "undefined") module.exports = Live3D;
