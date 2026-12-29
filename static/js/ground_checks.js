// Pixel coordinates always refer to the frozen original, including on a resized canvas.
const groundChecks = (() => {
  let pending = null, picking = false, generation = 0, errors = [];
  function read() {
    const rows = JSON.parse($("checks").value);
    if (!Array.isArray(rows) || !rows.every(p => p && ["front", "back"].includes(p.view) &&
        [p.image, p.world_m].every(a => Array.isArray(a) && a.length === 2 && a.every(Number.isFinite)))) {
      throw Error("请检查地面点的视角、像素坐标与实测距离");
    }
    return rows;
  }
  function status(text) { $("check-status").textContent = text; }
  function projectionText(audit) {
    if (!audit) return "完成正面四角并填写场地宽长后可检查。";
    if (!Number.isFinite(audit.max_reprojection_px)) return "无法检查拍速几何，请核对四角及相机高度。";
    if (audit.model === "fixed_pitch_seven_point_v1") {
      return "挥拍采用独立的七点模型，修改地面四角不会更新此模型。相机高 " +
        audit.camera_height_m.toFixed(2) + " m，下俯 " + audit.camera_pitch_deg.toFixed(2) +
        "°，七点最大重投影误差 " + audit.max_reprojection_px.toFixed(2) + " px，门限 " +
        audit.tolerance_px + " px。" + (audit.eligible ? "自检通过，等高水平速度仅供参考，未独立验证。" : "自检未通过，暂停换算 km/h。");
    }
    const result = audit.reason ? "暂停换算 km/h。请核对原图四角、实测宽长、镜头畸变和相机高度。" :
      "模型自检通过。换算还需两帧在测量高度对应的场地范围内，且测量点和时间有效。精度仍待独立验证。";
    return result + " 按相机高 " + audit.camera_height_m + " m、主点居中、方形像素、无畸变计算，" +
      "四角最大重投影残差 " + audit.max_reprojection_px.toFixed(1) + " px（自检容差 " + audit.tolerance_px +
      " px）。该残差只反映模型假设，不代表实测误差。";
  }
  function distance(metres) {
    return metres > 0 && metres < .001 ? "不足 0.1 cm" : (metres * 100).toFixed(1) + " cm";
  }
  function clear() {
    generation++;
    errors = [];
    picking = false;
    pending = null;
    $("pick-check").textContent = "在原图选点";
    $("pick-check").setAttribute("aria-pressed", "false");
    $("image").style.cursor = "";
    $("add-check").disabled = true;
    $("discard-check").hidden = true;
    $("check-location").textContent = "未选点";
    $("check-ab").value = "";
    $("check-ad").value = "";
    $("check-list").replaceChildren();
    $("check-now").disabled = true;
    $("projection-check").disabled = true;
    $("projection-status").textContent = projectionText(null);
    status("无独立检查点，精度未验证。");
  }
  function render(g) {
    const list = $("check-list");
    list.replaceChildren();
    $("pick-check").disabled = !context || pointsForView().length !== 4;
    $("check-now").disabled = true;
    if (!context) return;
    $("projection-check").disabled = draft.front.length !== 4;
    let rows;
    try { rows = read(); } catch {
      status("检查点格式有误，请在下方 JSON 中修正。");
      return;
    }
    $("check-now").disabled = !rows.length;
    function mark([x, y], name) {
      const r = Math.max(6, g.canvas.width / 175);
      g.save();
      g.strokeStyle = "#140e20";
      g.lineWidth = Math.max(1, r / 4);
      g.fillStyle = "#ffa4df";
      g.beginPath();g.arc(x, y, r, 0, Math.PI * 2);g.fill();g.stroke();
      g.font = "bold " + Math.round(r * 2.3) + "px system-ui";
      g.strokeText(name, x + r * 1.5, y);
      g.fillText(name, x + r * 1.5, y);
      g.restore();
    }
    if (pending) mark(pending.image, "+");
    rows.forEach((p, i) => {
      mark(p.image, String(i + 1));
      const item = document.createElement("li"), remove = document.createElement("button");
      const residual = Number.isFinite(errors[i]) ? "偏差 " + distance(errors[i]) : "待计算";
      const view = p.view === "front" ? "正面" : "镜中";
      item.textContent = view + " · 像素 " + p.image.map(n => n.toFixed(1)).join(", ") +
        " · 实测 " + p.world_m.join(", ") + " m · " + residual + " ";
      remove.type = "button";
      remove.textContent = "移除";
      remove.setAttribute("aria-label", "移除检查点 " + (i + 1));
      remove.onclick = () => {
        saveHistory();
        rows.splice(i, 1);
        $("checks").value = JSON.stringify(rows);
        draw();
      };
      item.append(remove);
      list.append(item);
    });
    if (!picking && !pending) status(!rows.length ? "无独立检查点，精度未验证。" :
      !errors.length ? "共 " + rows.length + " 个点。修改四角或尺寸后请重新计算。" :
      "最大偏差 " + distance(Math.max(...errors)) + "。仅用于核对标定，不参与评分。");
  }
  function showErrors(rows, audit) {
    $("projection-status").textContent = projectionText(audit);
    errors = rows.map(p => p.error_m);
    draw();
  }
  function select(point) {
    if (!picking && !pending) return false;
    if (pointsForView().some(([x,y]) => Math.hypot(point[0]-x, point[1]-y) < 1)) {
      status("请另选实测点，四个拟合角点不能用作验证。");
      return true;
    }
    pending = {view: $("view").value, image: point};
    picking = false;
    $("image").style.cursor = "";
    $("pick-check").textContent = "重新选点";
    $("pick-check").setAttribute("aria-pressed", "false");
    $("check-location").textContent = (pending.view === "front" ? "正面 " : "镜中 ") + point.map(n => n.toFixed(1)).join(", ");
    $("add-check").disabled = false;
    $("discard-check").hidden = false;
    status("请填写这个点距 A 沿 AB 与 AD 方向的实测距离。");
    draw();
    $("check-ab").focus();
    return true;
  }
  function bind() {
    clear();
    $("discard-check").onclick = () => { clear(); draw(); };
    $("pick-check").onclick = () => {
      if (picking) { clear(); draw(); return; }
      picking = true;
      pending = null;
      $("add-check").disabled = true;
      $("pick-check").textContent = "取消选点";
      $("pick-check").setAttribute("aria-pressed", "true");
      $("check-location").textContent = "等待点选";
      $("image").style.cursor = "crosshair";
      status("请在上方原图点击一个独立实测点，四角位置会保持不变。");
      draw();
      $("image").scrollIntoView({block:"nearest"});
    };
    $("add-check").onclick = () => {
      if (!pending) return;
      const world_m = [$("check-ab").valueAsNumber, $("check-ad").valueAsNumber];
      if (!world_m.every(Number.isFinite)) return status("请填写两项实测距离，可输入 0。");
      let rows;
      try { rows = read(); } catch { return status("请先修正 JSON 格式。"); }
      if (rows.some(p => p.view === pending.view && Math.hypot(...p.image.map((v,i) => v-pending.image[i])) < 1)) {
        return status("与已有检查点重复，请重新选点。");
      }
      rows.push({...pending, world_m});
      saveHistory();
      $("checks").value = JSON.stringify(rows);
      draw();
    };
    $("projection-check").onclick = $("check-now").onclick = async () => {
      const turn = ++generation;
      $("projection-check").disabled = $("check-now").disabled = true;
      try {
        const calibration = exportDocument();
        const result = await request("/api/ground/check", {...selection(), context_id:context.context_id, calibration});
        if (turn === generation) showErrors(result.check_points, result.projection_audit);
      } catch (e) {
        if (turn === generation) $("projection-status").textContent = "检查失败，" + e.message;
      } finally {
        if (turn === generation) draw();
      }
    };
  }
  return {bind, select, render, clear, showErrors, projectionText};
})();
