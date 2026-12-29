// Keep camera configuration, input resolution and independent measurements separate.
function groundStatus(info, imageSize) {
  const c = info?.calibration;
  if (!c && info?.calibration_unavailable_reason) return ["未应用共享标定", info.calibration_unavailable_reason];
  if (!c) return ["尚未标定", "不影响常规挥拍分析"];
  const id = info.application?.profile_id || c.calibration_id;
  const source = (info.application ? "机位共享" : "当前输入") + " · " + id.slice(0, 8);
  const size = c.image_size.join("×");
  if (imageSize && size !== imageSize) {
    return ["尺寸不符 · 请重新标定", source + " · 标定 " + size + "，原图 " + imageSize];
  }
  const errors = (c.check_points || []).map(p => p.error_m).filter(v => Number.isFinite(v) && v >= 0);
  const maximum = Math.max(...errors);
  const measured = errors.length ? errors.length + " 个检查点 · 最大偏差 " +
    (maximum > 0 && maximum < .001 ? "不足 0.1" : (100 * maximum).toFixed(1)) + " cm" : "无独立检查点 · 精度未验证";
  const checks = [];
  if (!imageSize) checks.push("待预览核对尺寸");
  if (!c.dimensions_measured) checks.push("宽长待实测");
  if (!c.camera_geometry_confirmed) checks.push("机位待核对");
  if (c.views?.back && !c.correspondence_confirmed) checks.push("镜中对应待核对");
  const audit = info.projection_audit;
  if (audit?.model === "fixed_pitch_seven_point_v1") {
    checks.push("挥拍相机 " + audit.camera_height_m.toFixed(2) + " m · 下俯 " + audit.camera_pitch_deg.toFixed(2) +
      "° · 七点最大误差 " + audit.max_reprojection_px.toFixed(2) + " px（门限 " + audit.tolerance_px +
      " px）" + (audit.eligible ? " · 仅供估算" : " · 暂停换算"));
  } else if (info.projection_audit?.reason === "projection_model_inconsistent") {
    checks.push("相机模型与四角不符，暂停拍速换算");
  } else if (info.projection_audit?.reason) checks.push("拍速投影条件待核对");
  if (errors.length) checks.push("偏差仅供核对");
  const state = c.camera_geometry_confirmed && c.dimensions_measured ? "正面标定已确认" : "已载入 · 待核对";
  return [state + " · " + measured, [source, size, ...checks].join(" · ")];
}

const calibrationPanel = (() => {
  let identity, originalSize, ground, readId = 0, overlayId = 0, objectUrl;
  const set = (key, title, source) => {
    $(key + "-summary").textContent = title;
    $(key + "-origin").textContent = source;
  };

  function render() {
    const profile = selectedStream();
    const historical = $("stream_id").value === "local_video" && state.videoProfile;
    const custom = $("stream_id").value === CUSTOM_STREAM_ID;
    const enabled = $("roi_enabled").checked && profile && profile.roi_enabled !== false;
    const size = profile?.frame_size?.every(n => n > 0) ? profile.frame_size.join("×") : "";
    const origin = historical ? "历史 " + profile.date : "当前机位";
    const version = (profile?.roi_revision || profile?.key || "").slice(0, 8);
    const revision = profile && !custom ? [origin, version].filter(Boolean).join(" · ") : "";
    const sourceSize = originalSize && originalSize !== size ? "原图 " + originalSize : "";
    const notice = historical && !$("history-confirm").checked ? "待核对" : "";
    const mirror = profile?.mirror_view;
    const hasMirror = mirror?.enabled !== false && mirror?.polygon?.length >= 3;
    const hasMask = mirror?.mask_polygon?.length >= 3;
    const count = profile?.exclusion_polygons?.length || 0;
    set("court", custom ? "按码流匹配" : !enabled ? "全画面" :
      profile.points?.length === 4 ? "四角已配置" : "四角未配置",
      [revision, size, sourceSize, notice].filter(Boolean).join(" · ") || "未绑定机位");
    set("mirror", custom ? "按码流匹配" : !enabled ? "未应用机位区域" :
      !hasMirror ? "未配置镜面区域" : "已划镜面 · " + (hasMask ? "含人像遮罩" : "无人像遮罩"),
      [revision, count ? count + " 个排除区" : "", $("algo2_dual_view").checked ? "双视角已选" : "双视角关闭"]
        .filter(Boolean).join(" · "));
    if (Array.isArray(ground)) set("ground", ...ground);
    else set("ground", ...groundStatus(ground, originalSize));
  }

  function closeOverlay() {
    overlayId++;
    const img = $("history-image");
    img.hidden = true;
    img.removeAttribute("src");
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    $("reference-alpha").hidden = true;
    const btn = $("compare-reference");
    btn.disabled = false;
    btn.textContent = "叠加历史画面";
    btn.setAttribute("aria-pressed", "false");
    $("reference-description").textContent = "对照固定场线、墙角与网柱。镜头移动或裁剪后需重新描点。";
  }

  function resetPreview() {
    closeOverlay();
    originalSize = null;
    $("reference-tools").hidden = true;
    if (state.videoProfile) {
      $("history-confirm").checked = false;
      $("history-confirm").disabled = true;
    }
  }

  async function update(force = false) {
    const stream_id = $("stream_id").value;
    const video = stream_id === "local_video";
    const video_id = video ? state.videoId : "";
    const mapped_stream_id = video ? $("mapped_stream_id").value : "";
    const next = [stream_id, video_id, mapped_stream_id, state.videoProfile?.key].join("|");
    if (identity === next && !force) return render();
    if (identity !== next) resetPreview();
    identity = next;
    const turn = ++readId;
    const custom = stream_id === CUSTOM_STREAM_ID;
    if (custom || !stream_id || (video && !video_id)) {
      ground = custom ? ["按码流绑定", "请在已配置机位下核对标定"] : ["待选择输入", "先选择原片或机位"];
      return render();
    }
    ground = ["正在读取标定…", ""];
    render();
    try {
      const history_key = video ? state.videoProfile?.key : undefined;
      const res = await api("/api/ground/info", {method: "POST",
        body: JSON.stringify({stream_id, video_id, mapped_stream_id, history_key})});
      const value = await res.json();
      if (turn !== readId) return;
      ground = value;
    } catch {
      if (turn !== readId) return;
      ground = ["无法读取标定", "请刷新预览或打开标定页检查"];
    }
    render();
  }

  async function toggleOverlay() {
    if (objectUrl) return closeOverlay();
    const p = state.videoProfile, turn = ++overlayId;
    if (!p?.reference_key || $("reference-tools").hidden) return;
    const btn = $("compare-reference"), desc = $("reference-description");
    btn.disabled = true;
    desc.textContent = "读取同一历史配置的原片首帧…";
    try {
      const response = await api("/api/video/reference", {method: "POST", body: JSON.stringify({
        video_id: state.videoId, mapped_stream_id: p.stream_id, history_key: p.key, reference_key: p.reference_key
      })});
      const blob = await response.blob();
      if (turn !== overlayId) return;
      const img = $("history-image"), current = $("preview-image");
      objectUrl = URL.createObjectURL(blob);
      img.src = objectUrl;
      await img.decode();
      if (turn !== overlayId) return;
      if (Math.abs((img.naturalWidth / img.naturalHeight) / (current.naturalWidth / current.naturalHeight) - 1) > .01) {
        throw Error("两段画面的宽高比不同，无法直接叠加。请重新标定。");
      }
      img.hidden = false;
      $("reference-alpha").hidden = false;
      $("reference-opacity").oninput();
      btn.textContent = "关闭叠加";
      btn.setAttribute("aria-pressed", "true");
      desc.textContent = "历史首帧 · " + p.reference_date + "。拖动滑块核对固定场线，画面未做配准。";
    } catch (error) {
      if (turn !== overlayId) return;
      closeOverlay();
      desc.textContent = error.message;
    } finally {
      if (turn === overlayId) btn.disabled = false;
    }
  }

  function init() {
    $("inspect-ground").onclick = () => $("open-ground-calibration").click();
    $("compare-reference").onclick = toggleOverlay;
    $("reference-opacity").oninput = () => {
      const n = $("reference-opacity").value;
      $("reference-value").textContent = n + "%";
      $("history-image").style.opacity = n / 100;
    };
    for (const key of ["roi_enabled", "algo2_dual_view", "history-confirm"]) {
      $(key).addEventListener("change", () => update());
    }
    window.addEventListener("storage", event => {
      if (event.key === "tennis-ground-saved") update(true);
    });
  }

  function loaded(size, annotated) {
    originalSize = /^\d+x\d+$/.test(size) ? size.replace("x", "×") : null;
    const p = state.videoProfile;
    $("reference-tools").hidden = !annotated || !p?.reference_key || !!p.exact;
    if (Array.isArray(ground) && ground[0] === "无法读取标定") update(true);
    else render();
  }

  return {init, update, loaded, resetPreview};
})();
