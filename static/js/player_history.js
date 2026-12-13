function mountPlayerTrainingHistory({ api, onChanged, showToast, strokeLabel, playerOptions }) {
  const endpoint = "/api/players/training-history";
  const limit = 25;
  const state = { playerId: null, mode: "forehand", scope: "player", offset: 0, player: null, detail: null };
  const byId = id => document.getElementById(id);
  const entriesList = byId("history-entries");
  const purgeAll = byId("history-purge-all");
  const pagination = byId("history-pagination");
  const status = byId("history-message");
  const avatar = byId("history-student-avatar");
  const eventDetail = byId("history-event-detail");
  const eventTitle = byId("history-event-title");
  const eventFilter = byId("history-event-stroke");
  const eventBody = byId("history-events");
  const reviewDisclosure = byId("history-review-disclosure");
  const reviewBody = byId("history-review-list");
  const dialog = byId("history-confirm-dialog");
  const confirmSubmit = byId("history-confirm-submit");
  const confirmCancel = byId("history-confirm-cancel");
  const confirmError = byId("history-confirm-error");
  const confirmTarget = byId("history-confirm-target");
  const removalText = byId("history-removal-text");
  const removeSource = byId("history-remove-source");
  const scopeButtons = Array.from(document.querySelectorAll("[data-history-scope]"));
  const dateFormat = new Intl.DateTimeFormat("zh-CN", {
    year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second:"2-digit", timeZone:"Asia/Shanghai", hour12:false,
  });
  const numberFormat = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });
  let catalogueRequest = 0;
  let reviewRequest = 0;
  let confirmation = null;
  let confirmationPending = false;
  let purgeBatch = null;

  function element(tag, text = "", className = "") {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
  }

  function artifactUrl(value) {
    if (typeof value !== "string" || !value.startsWith("/artifacts/") || value.includes("\\")) return "";
    try {
      const url = new URL(value, window.location.origin);
      return url.origin === window.location.origin && url.pathname.startsWith("/artifacts/") && !url.search && !url.hash
        ? url.pathname : "";
    } catch (_) {
      return "";
    }
  }

  function addLink(parent, label, value) {
    const url = artifactUrl(value);
    if (!url) return false;
    const link = element("a", label, "button ghost");
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener";
    parent.append(link);
    return true;
  }

  function addAction(parent, label, listener) {
    const button = element("button", label, "button");
    button.type = "button";
    button.addEventListener("click", listener);
    parent.append(button);
    return button;
  }

  function showImage(container, value, alt, fallback) {
    let url = artifactUrl(value);
    if (typeof value === "string" && value.startsWith("/api/players/avatar?")) {
      const photo = new URL(value, window.location.origin);
      if (photo.searchParams.get("player_id") === state.playerId) url = photo.href;
    }
    container.textContent = fallback;
    if (!url) return;
    const picture = element("img");
    picture.alt = alt;
    picture.loading = "lazy";
    picture.addEventListener("error", () => {
      if (picture.parentNode === container) container.textContent = fallback;
    }, { once: true });
    picture.src = url;
    container.replaceChildren(picture);
  }

  function historyTime(record) {
    const date = new Date(Number(record.timestamp) * 1000);
    const basis = {osd:"OSD",osd_inferred:"OSD 回推",analysis:"分析时间"}[record.time_basis];
    return Number(record.timestamp) > 0 && Number.isFinite(date.getTime())
      ? [dateFormat.format(date),basis].filter(Boolean).join(" · ") : (record.display_time || record.created_at || "时间未知");
  }

  function sourceLabel(value) {
    if (typeof value !== "string" || !value.trim()) return "";
    if (value.includes("://")) return "相机录像";
    if(/^[a-f0-9]{32}\.\w+$/i.test(value))return "本地录像";
    return value.split(/[\\/]/).pop() || "";
  }

  function elapsedLabel(seconds) {
    const minutes = Math.floor(seconds / 60);
    if (minutes < 1) return "不到 1 分钟";
    if (minutes < 60) return `${minutes} 分钟`;
    return `${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分钟`;
  }

  function currentPlayer() {
    return state.player?.player_id === state.playerId ? state.player : null;
  }

  function renderIdentity(player) {
    byId("history-student-name").textContent = player?.display_name || "尚未选择学员";
    if (player?.player_id) byId("history-student-name").title = player.player_id;
    else byId("history-student-name").removeAttribute("title");
    const initial = Array.from(player?.display_name || "学")[0];
    showImage(avatar, player?.avatar?.url, "", initial);
  }

  function updateDetailSelection() {
    entriesList.querySelectorAll("[data-history-session]").forEach(row => {
      if (row.dataset.historySession === state.detail?.sessionId) row.setAttribute("aria-current", "true");
      else row.removeAttribute("aria-current");
    });
  }

  function closeDetail(restoreFocus = false) {
    const trigger = state.detail?.trigger;
    state.detail = null;
    eventDetail.hidden = true;
    eventBody.replaceChildren();
    updateDetailSelection();
    if (restoreFocus && trigger?.isConnected) trigger.focus();
  }

  function renderRow(entry) {
    const row = element("li", "", "history-row");
    row.dataset.historySession = entry.session_id;
    const screenshot = element("span", "", "history-preview");
    showImage(screenshot, entry.preview_url, "训练截图", "无截图");
    const description = element("div", "", "history-description");
    const title = element("strong", historyTime(entry));
    const statuses = [];
    if (entry.file_status === "archived") statuses.push("已归档");
    if (entry.file_status === "missing") statuses.push("训练文件缺失");
    if (entry.file_status === "conflict") statuses.push("文件冲突");
    if (entry.file_status !== "archived" && (entry.registered === false || entry.needs_reindex)) statuses.push("待入库");
    description.append(title);
    if (statuses.length) description.append(element("span", statuses.join(" · "), "history-state"));
    const owner = entry.player_id && entry.player_id !== "default"
      ? (entry.player_name || entry.player_id) : (entry.file_status === "archived" ? "" : "待认领");
    const source = sourceLabel(entry.source_name) || entry.session_id;
    const identity = element("p", [owner, source, `${entry.event_count ?? 0} 拍`].filter(Boolean).join(" · "), "history-detail-text");
    identity.title = entry.session_id;
    description.append(identity);
    const strokes = ["forehand", "single_handed_backhand", "two_handed_backhand"]
      .filter(key => entry.strokes?.[key] > 0).map(key => `${strokeLabel(key)} ${entry.strokes[key]}`);
    if (entry.strokes?.other > 0) strokes.push(`其他 ${entry.strokes.other}`);
    if (typeof entry.near_seconds === "number") strokes.push(`距该学员最近一场已归属训练 ${elapsedLabel(entry.near_seconds)}`);
    if (strokes.length) description.append(element("p", strokes.join(" · "), "history-detail-text"));

    const actions = element("div", "", "history-actions");
    addAction(actions, "逐拍与指标", event => openDetails(entry.session_id, { entry, trigger: event.currentTarget }));
    const report = addLink(actions, "报告", entry.links?.report);
    const analysisVideo = addLink(actions, "分析视频", entry.links?.analysis_video);
    const sourceVideo = entry.links?.source_video !== entry.links?.analysis_video && addLink(actions, "原视频", entry.links?.source_video);
    if (entry.file_status === "available" && (!report || (!analysisVideo && !sourceVideo))) {
      const missing = [!report && "无报告", !analysisVideo && !sourceVideo && "无会话视频"].filter(Boolean);
      description.append(element("p", missing.join(" · "), "history-detail-text"));
    }
    if (state.scope === "deleted") {
      addAction(actions, "恢复记录", () => openConfirmation("restore", entry));
      if (entry.purgeable) {
        addAction(actions, "彻底删除", () => openConfirmation("purge", entry)).classList.add("history-delete");
      }
    } else if (entry.file_status === "archived") {
      addAction(actions, "恢复并入库", () => openConfirmation("restore-archive", entry));
    } else if (entry.deletable) {
      addAction(actions, "删除记录", () => openConfirmation("delete", entry)).classList.add("history-delete");
    }
    const player = currentPlayer();
    if (state.scope !== "deleted" && entry.registered && entry.file_status === "available") {
      if (entry.player_id !== "default") addAction(actions, "重新指定学员", () => openConfirmation("reassign", entry));
      if (entry.player_id === "default" && player && player.player_id !== "default") {
        addAction(actions, "确认学员", () => openConfirmation("assign", entry, player));
      }
      if (player && player.player_id !== "default" && entry.player_id === player.player_id
          && artifactUrl(entry.preview_url) && player.avatar?.session_id !== entry.session_id) {
        addAction(actions, "设为头像", () => openConfirmation("avatar", entry, player));
      }
    }
    if (entry.registered && entry.file_status === "available") {
      addAction(actions, "彻底删除", () => openConfirmation("purge-session", entry)).classList.add("history-delete");
    }
    row.append(screenshot, description, actions);
    return row;
  }

  async function loadCatalogue() {
    const request = ++catalogueRequest;
    const { playerId, scope, offset } = state;
    entriesList.hidden = true;
    entriesList.replaceChildren();
    pagination.hidden = true;
    purgeAll.hidden = true;
    purgeBatch = null;
    if (!playerId && scope === "player") {
      status.textContent = "请选择学员查看训练。";
      return;
    }
    status.textContent = "正在加载训练历史…";
    try {
      const params = new URLSearchParams({ scope, offset, limit });
      if (playerId) params.set("player_id", playerId);
      const response = await api(`${endpoint}?${params}`);
      const data = await response.json();
      if (request !== catalogueRequest) return;
      if (playerId && data.player?.player_id !== playerId) throw new Error("学员身份与请求不一致");
      state.player = playerId ? data.player : null;
      renderIdentity(state.player);
      const records = Array.isArray(data.entries) ? data.entries : [];
      const total = Number(data.total) || 0;
      if (offset && offset >= total) {
        state.offset = Math.max(0, Math.ceil(total / limit) - 1) * limit;
        return loadCatalogue();
      }
      if (!records.length) {
        status.textContent = {
          player: "该学员暂无训练记录。", unassigned: "暂无待认领训练。",
          archived: "暂无归档记录。", deleted: "暂无已删除的训练记录。",
        }[scope];
        return;
      }
      if (scope === "deleted" && data.purge?.count > 0) {
        purgeBatch = data.purge;
        purgeAll.textContent = `彻底删除 ${purgeBatch.count} 条空记录`;
        purgeAll.hidden = false;
      }
      const hint = scope === "unassigned" ? (playerId && playerId !== "default"
        ? "时间接近仅供参考。请核对截图后确认学员。" : "先选择具体学员，再核对待认领训练。") : "";
      status.textContent = [`共 ${total} 条记录 · 含不同分析版本，不受动作和日期筛选影响 · 北京时间`, hint].filter(Boolean).join(" · ");
      entriesList.replaceChildren(...records.map(renderRow));
      entriesList.scrollTop = 0;
      entriesList.hidden = false;
      updateDetailSelection();
      pagination.hidden = total <= limit;
      byId("history-page-number").textContent = `${offset + 1}–${offset + records.length} / ${total}`;
      byId("history-previous").disabled = offset === 0;
      byId("history-next").disabled = offset + records.length >= total;
    } catch (error) {
      if (request !== catalogueRequest) return;
      status.textContent = `加载训练历史失败。${error.message}`;
      addAction(status, "重试", loadCatalogue);
    }
  }

  function renderEvent(item) {
    const row = element("li", "", "history-event");
    const name = { Forehand: "正手", Backhand: "反手｜未标双反", "Two-Handed Backhand": "双手反手" }[item.stroke_type];
    row.append(element("strong", `第 ${item.event_id} 拍 · ${name || item.stroke_type || "动作未分类"}`));
    const frames = [["起始帧", item.start_frame], ["触球候选帧", item.contact_frame], ["结束帧", item.end_frame]]
      .filter(([, frame]) => Number.isSafeInteger(frame) && frame >= 0).map(([label, frame]) => `${label} ${frame}`);
    row.append(element("p", frames.join(" · ") || "暂无源帧锚点", "history-detail-text"));
    const metrics = element("dl", "", "history-metrics");
    for (const metric of item.metrics || []) {
      const value = typeof metric.value_num === "number" && Number.isFinite(metric.value_num)
        ? numberFormat.format(metric.value_num) : metric.value_text;
      if (value == null || value === "") continue;
      const field = element("div");
      field.append(element("dt", metric.metric_label || metric.metric_key), element("dd", [value, metric.unit].filter(Boolean).join(" ")));
      metrics.append(field);
    }
    row.append(metrics.childElementCount ? metrics : element("p", "无可用指标", "history-detail-text"));
    const actions = element("div", "", "history-actions");
    const clip = addLink(actions, "单拍视频", item.clip_url);
    const freeze = addLink(actions, "触球定格", item.freeze_url);
    if (!clip && !freeze) actions.append(element("span", "无可用单拍视频或定格图", "history-detail-text"));
    row.append(actions);
    return row;
  }

  async function loadDetails(detail) {
    const { sessionId, filter, eventId, entry } = detail;
    eventBody.replaceChildren(element("p", "正在读取逐拍记录…", "history-message"));
    try {
      const params = new URLSearchParams({ session_id: sessionId, stroke_type: filter });
      const response = await api(`${endpoint}/events?${params}`);
      const data = await response.json();
      if (state.detail !== detail) return;
      if (data.session_id !== sessionId) throw new Error("会话身份与请求不一致");
      const events = (Array.isArray(data.events) ? data.events : []).filter(item =>
        Number.isSafeInteger(item.event_id) && item.event_id >= 0 && (eventId == null || item.event_id === eventId));
      if (eventId != null && events.length > 1) throw new Error("逐拍 ID 重复，无法确认报告引用");
      const links = element("div", "", "history-actions");
      addLink(links, "事件 JSON", entry?.links?.events);
      addLink(links, "证据清单", entry?.links?.manifest);
      eventBody.replaceChildren(links);
      if (events.length) {
        const list = element("ol", "", "history-events");
        list.append(...events.map(renderEvent));
        eventBody.append(list);
      } else {
        const empty = eventId != null ? "该拍记录或证据已不可用。"
          : (filter === "all" ? "本场没有可读的逐拍记录。" : "本场暂无所选动作的逐拍记录。");
        eventBody.append(element("p", empty, "history-message"));
      }
    } catch (error) {
      if (state.detail !== detail) return;
      const message = element("p", `读取逐拍记录失败。${error.message}`, "history-message");
      addAction(message, "重试", () => loadDetails(detail));
      eventBody.replaceChildren(message);
    }
  }

  function openDetails(sessionId, { entry, eventId, trigger }) {
    const filter = eventId != null || state.mode === "ab" || state.mode === "backhand" ? "all" : state.mode;
    const detail = { sessionId, filter, eventId, entry, trigger };
    state.detail = detail;
    eventFilter.value = filter;
    eventTitle.textContent = entry ? `逐拍与指标 · ${historyTime(entry)}` : `训练 ${sessionId} · 第 ${eventId} 拍`;
    eventDetail.hidden = false;
    updateDetailSelection();
    eventTitle.focus();
    loadDetails(detail);
  }

  function renderReview(review) {
    const item = element("details", "", "history-review");
    const reviewStatus = review.stale ? "证据已更新" : (!review.evidence_version ? "旧版证据规则" : "");
    const heading = [historyTime(review), strokeLabel(review.stroke_side), review.model, reviewStatus].filter(Boolean).join(" · ");
    item.append(element("summary", heading), element("p", review.review_text || "报告正文不可用", "history-review-text"));
    const refs = (Array.isArray(review.swing_refs) ? review.swing_refs : []).filter(ref =>
      typeof ref.session_id === "string" && ref.session_id && Number.isSafeInteger(ref.event_id) && ref.event_id >= 0);
    if (!refs.length) {
      item.append(element("p", "仅有报告文本，未记录逐拍证据。", "history-detail-text"));
      return item;
    }
    const list = element("ul", "", "history-events");
    for (const ref of refs) {
      const row = element("li", "", "history-event");
      const reference = [ref.reference_label, ref.session_id, `第 ${ref.event_id} 拍`].filter(Boolean).join(" · ");
      row.append(element("p", reference, "history-detail-text"));
      const actions = element("div", "", "history-actions");
      addAction(actions, "逐拍与指标", event => openDetails(ref.session_id, { eventId: ref.event_id, trigger: event.currentTarget }));
      const clip = addLink(actions, "报告引用视频", ref.clip_url);
      const freeze = addLink(actions, "报告引用定格", ref.freeze_url);
      if (!clip && !freeze) actions.append(element("span", "引用片段或截图不可用", "history-detail-text"));
      row.append(actions);
      list.append(row);
    }
    item.append(list);
    return item;
  }

  async function loadReviews() {
    const request = ++reviewRequest;
    const { playerId, mode } = state;
    reviewBody.replaceChildren();
    if (!reviewDisclosure.open) return;
    if (!playerId) {
      reviewBody.append(element("p", "请选择学员查看已保存的教练报告。", "history-message"));
      return;
    }
    reviewBody.append(element("p", "正在加载教练报告…", "history-message"));
    try {
      const params = new URLSearchParams({ player_id: playerId, limit: 20 });
      if (mode !== "ab") params.set("stroke_side", mode);
      const response = await api(`/api/players/coach-reviews?${params}`);
      const data = await response.json();
      if (request !== reviewRequest) return;
      const reviews = Array.isArray(data) ? data : [];
      const items = reviews.filter(item => item.player_id === playerId && (mode === "ab" || item.stroke_side === mode)).map(renderReview);
      reviewBody.replaceChildren(...(items.length ? items : [element("p", "当前范围暂无已保存的教练报告。", "history-message")]));
    } catch (error) {
      if (request !== reviewRequest) return;
      const message = element("p", `加载报告存档失败。${error.message}`, "history-message");
      addAction(message, "重试", loadReviews);
      reviewBody.replaceChildren(message);
    }
  }

  function updateRemoval() {
    if (confirmation?.action !== "purge-session") return;
    const plan = confirmation.plan;
    confirmSubmit.disabled = confirmationPending || !plan || removalText.value.trim() !== "彻底删除";
    if (!plan) return;
    const deleting = plan.source_allowed && removeSource.checked;
    byId("history-source-notice").textContent = deleting
      ? "本场分析和上传原片将一起永久删除。" : plan.source_reason || "保留上传原片，可供再次分析。";
    confirmSubmit.textContent = deleting ? "永久删除分析和原片" : "永久删除本场分析";
  }

  async function previewRemoval(request) {
    const { entry } = request;
    const size = n => n < 1048576 ? Math.ceil(n / 1024) + " KB" : (n / 1048576).toFixed(1) + " MB";
    const summary = byId("history-removal-size");
    summary.textContent = "正在核对文件和其他训练的引用…";
    byId("history-source-option").hidden = true;
    byId("history-source-notice").textContent = "";
    try {
      const response = await api(endpoint + "/purge-preview", {method:"POST", body:JSON.stringify({
        session_id:entry.session_id, expected_player_id:entry.player_id
      })});
      const plan = await response.json();
      if (confirmation !== request || !dialog.open) return;
      request.plan = plan;
      summary.textContent = `${entry.player_name || "待认领"} · ${plan.event_count} 拍 · ${plan.files} 个分析文件，共 ${size(plan.bytes)}`;
      byId("history-source-option").hidden = !plan.source_allowed;
      byId("history-source-size").textContent = "（" + size(plan.source_bytes) + "）";
      removeSource.disabled = !plan.source_allowed;
      removalText.disabled = false;
      updateRemoval();
    } catch (error) {
      if (confirmation !== request) return;
      summary.textContent = "尚未删除任何内容";
      confirmError.textContent = error.message;
      confirmError.hidden = false;
    }
  }

  function openConfirmation(action, entry, player = null) {
    if (dialog.open || (player && state.playerId !== player.player_id)) return;
    confirmation = { action, entry, player };
    const removal = action === "purge-session";
    const permanent = action === "purge" || removal;
    byId("history-removal").hidden = !removal;
    removeSource.checked = false;
    removeSource.disabled = removalText.disabled = true;
    removalText.value = "";
    const reassign = action === "reassign";
    const label = {
      assign: "确认训练归属", avatar: "设置学员头像", delete: "删除训练记录", restore: "恢复训练记录",
      purge: "彻底删除训练记录", reassign: "重新指定学员", "restore-archive": "恢复归档训练",
      "purge-session": "彻底删除本场训练",
    }[action];
    byId("history-confirm-title").textContent = label;
    byId("history-confirm-summary").textContent = permanent && entry.revision
      ? `清理整个「已删除」列表中符合条件的 ${entry.count} 条空记录。`
      : `${historyTime(entry)} · ${sourceLabel(entry.source_name) || entry.session_id}`;
    const notice = byId("history-confirm-notice");
    const notices = {
      avatar: "优先从本场原片截取单人头像，无法裁剪时使用训练截图。缩略图仅保存在本机数据库。",
      purge: "记录将从当前数据库永久删除，无法在页面恢复。",
      "purge-session": "永久移除本场记录、分析视频、报告、截图和逐拍数据，无法从「已删除」恢复。",
      delete: "记录会移到「已删除」并移出日常统计。原有文件和逐拍数据会保留，可以恢复。",
      "restore-archive": "恢复会话并重建逐拍指标索引。未分配的记录可在「待认领」指定学员。同源视频仍按去重设置统计。",
    };
    notice.textContent = notices[action] || "";
    notice.hidden = !notices[action];
    const current = currentPlayer();
    const identity = player || (reassign && current?.player_id === entry.player_id ? current : null);
    byId("history-confirm-images").hidden = !player && !reassign;
    if (player || reassign) {
      const name = identity?.display_name || entry.player_name || entry.player_id;
      byId("history-confirm-player").textContent = reassign ? `当前归属 ${name}` : `${name} · 当前头像`;
      showImage(byId("history-confirm-avatar"), identity?.avatar?.url, `${name}当前头像`, "无可用头像");
      showImage(byId("history-confirm-preview"), entry.preview_url, "本场训练截图", "暂无训练截图");
    }
    byId("history-confirm-target-field").hidden = !reassign;
    confirmTarget.disabled = !reassign;
    if (reassign) {
      const options = playerOptions().filter(option => option.value && option.value !== "default" && option.value !== entry.player_id);
      const placeholder = new Option(options.length ? "请选择目标学员" : "请先新建另一位学员", "", true, true);
      placeholder.disabled = true;
      confirmTarget.replaceChildren(placeholder, ...options.map(option => new Option(option.textContent, option.value)));
    }
    confirmError.hidden = true;
    confirmSubmit.disabled = reassign || removal;
    confirmSubmit.textContent = {
      assign: `确认归属给${player?.display_name ?? ""}`, avatar: "保存本场头像",
      delete: "确认删除", restore: "确认恢复", purge: "确认彻底删除", reassign: "确认重新指定",
      "restore-archive": "确认恢复并入库",
      "purge-session": "永久删除本场分析",
    }[action];
    confirmSubmit.classList.toggle("danger", permanent);
    confirmSubmit.classList.toggle("primary", !permanent);
    dialog.showModal();
    if (removal) previewRemoval(confirmation);
    if (reassign) confirmTarget.focus();
  }

  async function submitConfirmation(event) {
    event.preventDefault();
    if (!confirmation || confirmationPending) return;
    const { action, entry, player } = confirmation;
    const reassign = action === "reassign";
    const payload = action === "purge" && entry.revision
      ? { revision: entry.revision } : { session_id: entry.session_id };
    const removal = action === "purge-session";
    if (removal) {
      if (!confirmation.plan || removalText.value.trim() !== "彻底删除") return;
      Object.assign(payload, {expected_player_id:entry.player_id, revision:confirmation.plan.revision,
        remove_source:removeSource.checked, confirmation:removalText.value.trim()});
      removalText.disabled = removeSource.disabled = true;
    }
    if (action === "delete" && entry.deletion_snapshot) payload.snapshot_version = entry.deletion_snapshot;
    if (player) payload.player_id = player.player_id;
    if (reassign) {
      if (!confirmTarget.value) return;
      payload.player_id = confirmTarget.value;
      payload.expected_player_id = entry.player_id;
    }
    confirmationPending = true;
    confirmSubmit.disabled = true;
    confirmCancel.disabled = true;
    confirmTarget.disabled = true;
    confirmError.hidden = true;
    let result;
    try {
      const response = await api(`${endpoint}/${reassign ? "assign" : action}`, { method: "POST", body: JSON.stringify(payload) });
      if (reassign || action === "purge" || removal) result = await response.json();
    } catch (error) {
      if (removal) confirmation.plan = null;
      confirmError.textContent = error.message + (removal ? " 请关闭后重新核对。" : "");
      confirmError.hidden = false;
      return;
    } finally {
      confirmationPending = false;
      confirmSubmit.disabled = removal;
      confirmCancel.disabled = false;
      confirmTarget.disabled = !reassign;
    }
    dialog.close();
    if (["delete", "purge", "purge-session", "reassign", "restore-archive"].includes(action) && (entry.revision || state.detail?.sessionId === entry.session_id)) {
      closeDetail();
    }
    showToast({
      assign: `已归属给${player?.display_name ?? ""}`, avatar: "已设置学员头像",
      delete: "记录已移到「已删除」", restore: "记录已恢复",
      purge: `已彻底删除 ${result?.deleted_count ?? 0} 条记录`,
      "purge-session": result?.warning || (result?.source_deleted ? "已删除本场分析和上传原片" : "已删除本场分析，未删除原片"),
      reassign: `已重新归属给${result?.player_name ?? ""}`,
      "restore-archive": "训练已恢复并入库，可在「待认领」查看未分配记录",
    }[action]);
    await loadCatalogue();
    if (removal || reassign || ["assign", "delete", "restore", "purge", "restore-archive"].includes(action)) await onChanged();
  }

  async function reindex() {
    const button = byId("history-reindex");
    button.disabled = true;
    button.textContent = "正在扫描…";
    try {
      const response = await api(`${endpoint}/reindex`, { method: "POST", body: "{}" });
      const result = await response.json();
      const counts = [["新增", "added"], ["更新", "updated"], ["未变", "unchanged"], ["归档", "archived"],
        ["缺失", "missing"], ["冲突", "conflicts"], ["错误", "errors"]].map(([label, key]) =>
        `${label} ${Array.isArray(result[key]) ? result[key].length : (result[key] ?? 0)}`);
      showToast(`扫描完成。${counts.join(" · ")}`);
      closeDetail();
      await loadCatalogue();
      await onChanged();
    } catch (error) {
      showToast(`重新扫描失败。${error.message}`, true);
    } finally {
      button.disabled = false;
      button.textContent = "重新扫描";
    }
  }

  scopeButtons.forEach(button => button.addEventListener("click", () => {
    if (state.scope === button.dataset.historyScope) return;
    state.scope = button.dataset.historyScope;
    state.offset = 0;
    scopeButtons.forEach(item => {
      const selected = item === button;
      item.classList.toggle("active", selected);
      item.setAttribute("aria-pressed", String(selected));
    });
    closeDetail();
    loadCatalogue();
  }));
  byId("history-previous").addEventListener("click", () => {
    state.offset = Math.max(0, state.offset - limit);
    closeDetail();
    loadCatalogue();
  });
  byId("history-next").addEventListener("click", () => {
    state.offset += limit;
    closeDetail();
    loadCatalogue();
  });
  byId("history-reindex").addEventListener("click", reindex);
  purgeAll.addEventListener("click", () => {
    if (purgeBatch) openConfirmation("purge", purgeBatch);
  });
  byId("history-event-close").addEventListener("click", () => closeDetail(true));
  eventFilter.addEventListener("change", () => {
    if (!state.detail) return;
    state.detail = { ...state.detail, filter: eventFilter.value, eventId: null };
    eventTitle.textContent = state.detail.entry ? `逐拍与指标 · ${historyTime(state.detail.entry)}` : `训练 ${state.detail.sessionId}`;
    loadDetails(state.detail);
  });
  reviewDisclosure.addEventListener("toggle", loadReviews);
  byId("history-confirm-form").addEventListener("submit", submitConfirmation);
  removalText.addEventListener("input", updateRemoval);
  removeSource.addEventListener("change", () => { removalText.value = ""; updateRemoval(); });
  confirmTarget.addEventListener("change", () => {
    confirmSubmit.disabled = !confirmTarget.value;
  });
  confirmCancel.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", event => { if (confirmationPending) event.preventDefault(); });
  dialog.addEventListener("close", () => { confirmation = null; });

  return {
    setContext(playerId, mode) {
      const playerChanged = playerId !== state.playerId;
      const modeChanged = mode !== state.mode;
      state.playerId = playerId;
      state.mode = mode;
      if (playerChanged) {
        state.offset = 0;
        state.player = null;
        renderIdentity(null);
        closeDetail();
        loadCatalogue();
      }
      if (playerChanged || modeChanged) loadReviews();
    },
    refresh: loadCatalogue,
    refreshReviews(playerId, mode) {
      if (playerId === state.playerId && mode === state.mode) loadReviews();
    },
  };
}
