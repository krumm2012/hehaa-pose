    var activeVideoPlayers = typeof activeVideoPlayers !== "undefined" ? activeVideoPlayers : new Set();
    var lastEventsJson = typeof lastEventsJson !== "undefined" ? lastEventsJson : "";
    var filterOnlyValidSwings = typeof filterOnlyValidSwings !== "undefined" ? filterOnlyValidSwings : true;
    var latestRawEvents = typeof latestRawEvents !== "undefined" ? latestRawEvents : [];
    var selectedSessionId = typeof selectedSessionId !== "undefined"
      ? selectedSessionId
      : (typeof window !== "undefined" ? (new URLSearchParams(window.location.search).get("session_id") || "") : "");

    function isShadowEvent(ev) {
      if (!ev) return false;
      if (ev.is_shadow_swing === true) return true;
      if (ev.is_shadow_swing === false) return false;
      const ca = ev.evidence?.contact_analysis || ev.evidence?.classification_context?.contact_analysis;
      if (ca && typeof ca.is_shadow_swing === "boolean") return ca.is_shadow_swing;
      if (ca && ca.has_ball === false) return true;
      return false;
    }

    function providerStatus(events) {
      const badges = [];
      for (const [field,label] of [["llm_advice","Astra"],["deepseek_advice","DeepSeek"]]) {
        const rows = events.map(e=>e[field]).filter(r=>r?.status);
        if (!rows.length) continue;
        const count = status => rows.filter(r=>r.status===status).length;
        const blocked = rows.filter(r=>r.reason==="evidence_rejected").length;
        const waits = rows.map(r=>r.total_latency_ms).filter(Number.isFinite).sort((a,b)=>a-b);
        const n = waits.length;
        const p50 = n ? Math.round((waits[Math.floor((n-1)/2)]+waits[Math.floor(n/2)])/2) : null;
        badges.push(`<span>${label} · 已返回 ${count("ready")} · 处理中 ${count("pending")} · 证据拒绝 ${blocked} · 跳过 ${count("skipped")} · 其他失败 ${count("failed")+count("unavailable")-blocked}${n?" · 耗时中位 "+p50+" ms":""}</span>`);
      }
      return badges.length ? `<div class="coach-provider-stats">${badges.join("")}</div>` : "";
    }

    function renderSessionSummary(summary, events, sessionId) {
      const box = $("session-summary-box");
      if (!box) return;
      const currentSid = selectedSessionId || sessionId || "";
      const reviewLink = document.getElementById("astra-center");
      if (reviewLink) reviewLink.href = currentSid ? "/astra?session_id=" + encodeURIComponent(currentSid) : "/astra";
      if (!summary || !summary.total_swings || summary.total_swings === 0) {
        if (selectedSessionId) {
          box.hidden = false;
          box.innerHTML = `
            <div class="historical-session-banner">
              <span>🏛️ <strong>历史会话存档</strong>: <code>${escapeHtml(selectedSessionId)}</code> (暂无击球事件)</span>
              <button id="btn-return-live" class="button" style="font-size: 11px; padding: 3px 8px; cursor: pointer;" type="button">切回最新会话 ⚡</button>
            </div>
          `;
          const returnBtn = document.getElementById("btn-return-live");
          if (returnBtn) returnBtn.onclick = () => jumpToSession("");
          return;
        }
        box.hidden = true;
        box.innerHTML = "";
        return;
      }
      box.hidden = false;

      const total = summary.total_swings || 0;
      const valid = summary.valid_shots_count || 0;
      const dist = summary.distribution || {};
      const qm = summary.quality_metrics || {};
      const defs = summary.common_deficiencies || [];
      const trends = summary.score_trends || [];

      // Generate SVG trendline
      const validTrends = trends.filter(t => !t.is_shadow && t.score != null);
      let trendSvgHtml = "";
      if (validTrends.length >= 1) {
        const svgW = 420;
        const svgH = 110;
        const padX = 35;
        const padY = 20;
        const minS = 0;
        const maxS = 100;
        const rangeS = maxS - minS;

        const getY = (s) => svgH - padY - ((s - minS) / rangeS) * (svgH - 2 * padY);
        const getX = (idx, totalPts) => totalPts <= 1 ? svgW / 2 : padX + (idx / (totalPts - 1)) * (svgW - 2 * padX);

        const avgY = qm.average_score != null ? getY(qm.average_score) : null;
        const avgLine = avgY != null ? `<line x1="${padX}" y1="${avgY}" x2="${svgW - padX}" y2="${avgY}" stroke="rgba(0, 240, 255, 0.45)" stroke-dasharray="4,4" stroke-width="1.5" /><text x="${svgW - padX + 4}" y="${avgY + 3}" fill="#00f0ff" font-size="9">均分 ${qm.average_score}</text>` : "";

        let gridLines = [60, 80, 100].map(val => {
          const y = getY(val);
          return `<line x1="${padX}" y1="${y}" x2="${svgW - padX}" y2="${y}" stroke="rgba(255,255,255,0.06)" stroke-width="1" /><text x="${padX - 22}" y="${y + 3}" fill="rgba(255,255,255,0.3)" font-size="9">${val}</text>`;
        }).join("");

        const points = validTrends.map((t, idx) => ({
          x: getX(idx, validTrends.length),
          y: getY(t.score),
          score: t.score,
          eid: t.event_id,
          speed: t.speed_kmh,
          stroke: t.stroke_type,
        }));

        const polylineD = points.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
        const polylineArea = `${points[0].x.toFixed(1)},${svgH - padY} ` + polylineD + ` ${points[points.length - 1].x.toFixed(1)},${svgH - padY}`;

        const dots = points.map(p => `
          <g class="trend-point" data-eid="${p.eid}">
            <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4" fill="#00f0ff" stroke="#0a101a" stroke-width="2" />
            <title>Event #${p.eid} · ${p.stroke}: ${p.score}分 (${p.speed || '—'} km/h)</title>
          </g>
        `).join("");

        trendSvgHtml = `
          <svg viewBox="0 0 ${svgW} ${svgH}" class="score-trend-svg" preserveAspectRatio="none">
            <defs>
              <linearGradient id="trendGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#00f0ff" stop-opacity="0.25" />
                <stop offset="100%" stop-color="#00f0ff" stop-opacity="0.0" />
              </linearGradient>
            </defs>
            ${gridLines}
            ${avgLine}
            <polygon points="${polylineArea}" fill="url(#trendGrad)" />
            <polyline points="${polylineD}" fill="none" stroke="#00f0ff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />
            ${dots}
          </svg>
        `;
      } else {
        trendSvgHtml = `<div style="text-align:center; padding: 30px; color: var(--muted); font-size:12px;">暂无足够的有效击球评分数据</div>`;
      }

      const defPills = defs.length > 0 ? defs.map(d => {
        const cls = d.severity === "HIGH" ? "severity-high" : (d.severity === "MEDIUM" ? "severity-medium" : "severity-low");
        return `<span class="deficiency-pill ${cls}">⚠️ ${escapeHtml(d.message)} · <strong>${d.occurrence_rate_percent}%</strong> (${d.count}次)</span>`;
      }).join("") : `<span style="font-size:12px; color: var(--muted);">当前证据未产生技术纠错建议，仍需复核</span>`;

      box.innerHTML = `
        ${selectedSessionId ? `
          <div class="historical-session-banner">
            <span>🏛️ <strong>历史会话存档</strong>: <code>${escapeHtml(selectedSessionId)}</code> (${events.length} 次击球事件)</span>
            <button id="btn-return-live" class="button" style="font-size: 11px; padding: 3px 8px; cursor: pointer;" type="button">切回最新会话 ⚡</button>
          </div>
        ` : ""}
        <div class="summary-top-row">
          <div class="summary-title-group">
            <h3>本场训练概览</h3>
            <p>二维观测供回放核对，教练签分在整段核查中完成。</p>
          </div>
          <div class="summary-stats-pills">
            <span class="stat-pill highlight">可评分击球: ${valid}次</span>
            <span class="stat-pill" style="opacity: 0.85;">空挥试拍: ${dist.shadow_count || 0}次</span>
            <span class="stat-pill highlight">均分: ${qm.average_score != null ? qm.average_score + "分" : "—"}</span>
            <span class="stat-pill success">${escapeHtml(qm.stability_label || "—")}</span>
          </div>
        </div>

        ${providerStatus(events)}
        <div class="dist-bar-wrapper">
          <div class="dist-bar-labels">
            <span>正手: ${dist.forehand_count || 0}球 (${dist.forehand_ratio || 0}%)</span>
            <span>反手: ${dist.backhand_count || 0}球 (${dist.backhand_ratio || 0}%)</span>
            <span>空挥试拍: ${dist.shadow_count || 0}次 (${dist.shadow_ratio || 0}%)</span>
          </div>
          <div class="dist-stacked-bar">
            <div class="dist-segment forehand" style="width: ${dist.forehand_ratio || 0}%;" title="正手 ${dist.forehand_ratio || 0}%"></div>
            <div class="dist-segment backhand" style="width: ${dist.backhand_ratio || 0}%;" title="反手 ${dist.backhand_ratio || 0}%"></div>
            <div class="dist-segment shadow" style="width: ${dist.shadow_ratio || 0}%;" title="空挥 ${dist.shadow_ratio || 0}%"></div>
          </div>
        </div>

        <div class="summary-body-grid">
          <div class="trend-chart-box">
            <div class="chart-header">
              <strong>评分趋势</strong>
              <span>Std: ±${qm.score_std != null ? qm.score_std : '—'}分</span>
            </div>
            ${trendSvgHtml}
          </div>

          <div class="macro-diagnosis-box">
            <div class="chart-header">
              <strong>本场复核重点</strong>
            </div>
            <div class="macro-deficiencies-list">
              ${defPills}
            </div>
            <div class="macro-narrative-text">
              ${escapeHtml(summary.macro_diagnosis || "")}
            </div>
          </div>
        </div>
        ${renderMeasurementSummary(summary.analysis_metrics || [])}
      `;

      const returnBtn = document.getElementById("btn-return-live");
      if (returnBtn) returnBtn.onclick = () => jumpToSession("");
    }

    let activeDisplayedSessionId = "";
    let cachedSessionsList = [];
    let feedRequest = 0;
    let feedVersion = null;
    let sessionListRequest = 0;
    let assigningPlayer = false;

    function handleSwingsData(data, force = false) {
      if (!data || (selectedSessionId && data.session_id !== selectedSessionId)) return;
      // A pushed update supersedes any older poll, including a round trip A → B → A.
      feedRequest++;
      feedVersion = data.feed_version || null;
      const events = data.events || [];
      const summary = data.summary || {};
      const sid = data.session_id || "";
      if (activeDisplayedSessionId !== sid) {
        activeDisplayedSessionId = sid;
        visibleSwingLimit = 20;
        activeVideoPlayers.clear();
        $("swings-feed-list")?.replaceChildren();
        syncSessionPlayerDropdown();
      }
      latestRawEvents = events;
      const currentHash = JSON.stringify([sid, feedVersion || [events, summary], filterOnlyValidSwings, selectedSessionId]);
      if (!force && currentHash === lastEventsJson) return;
      lastEventsJson = currentHash;
      renderSessionSummary(summary, events, data.session_id);
      renderSwingsFeed(events);
    }

    async function pollSwings(force = false) {
      const request = ++feedRequest;
      const requestedSession = selectedSessionId;
      try {
        const url = requestedSession
          ? `/api/session/events?session_id=${encodeURIComponent(requestedSession)}`
          : "/api/session/events";
        const headers = feedVersion && !force ? {"If-None-Match": `"${feedVersion}"`} : {};
        const response = await api(url, {headers});
        if (response.status === 304 || !response.ok) return;
        const data = await response.json();
        if (request !== feedRequest || requestedSession !== selectedSessionId) return;
        handleSwingsData(data, force);
      } catch (err) {
        if (request === feedRequest && force) showToast("读取挥拍失败。" + err.message, true);
      }
    }

    async function loadSessionList() {
      const select = document.getElementById("history-session-select");
      if (!select) return;
      const request = ++sessionListRequest;
      try {
        const response = await api("/api/sessions");
        if (!response.ok) return;
        const sessions = await response.json();
        if (request !== sessionListRequest) return;
        cachedSessionsList = Array.isArray(sessions) ? sessions : [];
        select.innerHTML = '<option value="">⚡ 实时 / 最新会话</option>';
        cachedSessionsList.forEach(s => {
          const opt = document.createElement("option");
          opt.value = s.session_id;
          const active = s.is_active && state.status === "running";
          const view = s.view_mode === "dual_view" ? "双视角" : "单视角";
          opt.textContent = `${sessionLabel(s)} · ${view}${active ? " · 进行中" : ""}`;
          opt.title = `${s.session_id}`;
          select.appendChild(opt);
        });
        if (selectedSessionId && !cachedSessionsList.some(s => s.session_id === selectedSessionId)) {
          const external = document.createElement("option");
          external.value = selectedSessionId;
          external.textContent = "历史记录 · " + selectedSessionId;
          select.appendChild(external);
        }
        select.value = selectedSessionId;
        syncSessionPlayerDropdown();
      } catch (err) {
        console.error("加载历史会话列表异常:", err);
      }
    }

    function syncPlayerCompareLink() {
      const link = document.getElementById("header-player-compare-link");
      if (!link) return;
      const pid = document.getElementById("session-player-select")?.value;
      link.href = pid && pid!=="default" ? `/astra?view=growth&player_id=${encodeURIComponent(pid)}` : "/player-compare";
    }

    function syncSessionPlayerDropdown() {
      const playerSel = document.getElementById("session-player-select");
      if (!playerSel) return;
      const matched = cachedSessionsList.find(s => s.session_id === activeDisplayedSessionId);
      const hasOwner = matched && Array.from(playerSel.options).some(o => o.value === matched.player_id);
      if (activeDisplayedSessionId) {
        playerSel.value = hasOwner ? matched.player_id : "";
      }
      playerSel.disabled = assigningPlayer || Boolean(activeDisplayedSessionId && !hasOwner);
      syncPlayerCompareLink();
    }

    async function loadPlayers() {
      try {
        const response = await api("/api/players");
        if (!response.ok) return;
        const data = await response.json();
        const players = data.players || [];
        if (typeof populateVideoPlayers === "function") populateVideoPlayers(players);
        const sel = document.getElementById("session-player-select");
        if (sel) {
          const prev = sel.value;
          sel.innerHTML = "";
          players.forEach(p => {
            const opt = document.createElement("option");
            opt.value = p.player_id;
            opt.textContent = `${p.display_name}${p.session_count ? ` (${p.session_count})` : ""}`;
            sel.appendChild(opt);
          });
          if (prev && Array.from(sel.options).some(o => o.value === prev)) {
            sel.value = prev;
          }
        }
        syncSessionPlayerDropdown();
      } catch (err) {
        console.error("加载球员列表失败:", err);
      }
    }

    function createNewPlayer(forUpload = false) {
      const dialog = $("player-dialog"), form = $("player-form"), input = $("player-name");
      const submit = $("player-submit"), cancel = $("player-cancel"), error = $("player-error");
      const target = selectedSessionId || activeDisplayedSessionId;
      const session = cachedSessionsList.find(s => s.session_id === target);
      const upload = state.videoId;
      form.reset();
      error.hidden = true;
      $("player-bind-row").hidden = !forUpload && !session;
      $("player-bind").checked = forUpload || session?.player_id === "default";
      $("player-bind-text").textContent = forUpload ? "用于本次本地录像分析" :
        session ? `绑定当前场次 · ${new Date(session.timestamp * 1000).toLocaleString("zh-CN",{hour12:false})}（${session.player_name}）` : "";
      cancel.onclick = () => dialog.close();
      dialog.oncancel = e => { if (submit.disabled) e.preventDefault(); };
      form.onsubmit = async e => {
        e.preventDefault();
        if (submit.disabled) return;
        const name = input.value.trim();
        if (!name) {
          error.textContent = "请填写学员姓名或昵称";
          error.hidden = false;
          input.focus();
          return;
        }
        const bind = $("player-bind").checked;
        error.hidden = true;
        input.disabled = submit.disabled = cancel.disabled = $("player-bind").disabled = true;
        submit.textContent = "正在保存…";
        let created;
        try {
          const res = await api("/api/players", {method:"POST",body:JSON.stringify({display_name:name})});
          created = await res.json();
          if (!created?.player_id) throw Error("没有收到学员编号，请刷新后核对");
          if (bind && session && !forUpload) {
            await api("/api/sessions/assign-player", {method:"POST",body:JSON.stringify({
              session_id:target, player_id:created.player_id, expected_player_id:session.player_id
            })});
            await loadSessionList();
          }
          await loadPlayers();
          if (forUpload && bind && upload === state.videoId) {
            $("video-player").value = created.player_id;
            $("video-player").onchange?.();
          } else if (!forUpload && !target && !activeDisplayedSessionId) {
            $("session-player-select").value = created.player_id;
            syncPlayerCompareLink();
          }
          dialog.close();
          showToast(`已新增学员「${created.display_name}」` + (bind && session && !forUpload ? "，已绑定该场次" : ""));
        } catch (err) {
          if (created?.player_id) {
            dialog.close();
            showToast(`学员已创建，绑定未完成。${err.message}`,true);
            await Promise.all([loadSessionList(),loadPlayers()]);
          } else {
            error.hidden = false;
            error.textContent = "新增失败，请重试。" + err.message;
          }
        } finally {
          input.disabled = submit.disabled = cancel.disabled = $("player-bind").disabled = false;
          submit.textContent = "保存学员";
        }
      };
      dialog.showModal();
      input.focus();
    }

    async function assignCurrentSessionPlayer(playerId) {
      const session = cachedSessionsList.find(s => s.session_id === activeDisplayedSessionId);
      if (!session?.player_id || !playerId || assigningPlayer) return;
      assigningPlayer = true;
      $("session-player-select").disabled = true;
      try {
        await api("/api/sessions/assign-player", {
          method: "POST",
          body: JSON.stringify({
            session_id: session.session_id, player_id: playerId, expected_player_id: session.player_id
          }),
        });
      } catch (err) {
        showToast("绑定学员失败。" + err.message, true);
      } finally {
        await Promise.all([loadSessionList(), loadPlayers()]);
        assigningPlayer = false;
        syncSessionPlayerDropdown();
      }
    }

    function selectSwingSession(sid) {
      const sel = document.getElementById("history-session-select");
      if (sel) sel.value = sid;
      selectedSessionId = sid;
      const url = new URL(window.location.href);
      if (sid) url.searchParams.set("session_id", sid);
      else url.searchParams.delete("session_id");
      window.history.replaceState(window.history.state, "", url);
      handleSwingsData({session_id:sid, events:[]}, true);
    }

    function jumpToSession(sid) {
      selectSwingSession(sid);
      return pollSwings(true);
    }

    function initSessionHistorySelector() {
      const select = document.getElementById("history-session-select");
      if (select && !select.dataset.bound) {
        select.dataset.bound = "true";
        select.addEventListener("change", e => jumpToSession(e.target.value));
      }
      const playerSel = document.getElementById("session-player-select");
      if (playerSel && !playerSel.dataset.bound) {
        playerSel.dataset.bound = "true";
        playerSel.addEventListener("change", (e) => {
          assignCurrentSessionPlayer(e.target.value);
        });
      }
      const addBtn = document.getElementById("add-player-btn");
      if (addBtn && !addBtn.dataset.bound) {
        addBtn.dataset.bound = "true";
        addBtn.addEventListener("click", () => createNewPlayer());
        $("video-add-player")?.addEventListener("click", () => createNewPlayer(true));
      }
      loadPlayers();
    }

    function kinematicDisplay(seq, metric = {}) {
      const confidence = metric.confidence ?? seq.confidence ?? 0;
      const qualified = (metric.coach_eligible ?? seq.coach_eligible) === true && confidence > 0;
      const cross = seq.cross_validation || {};
      const unresolved = seq.sequence_quality === "UNRESOLVED_AT_FRAME_RATE" || (typeof seq.latency_hip_to_shoulder_ms === "number" && typeof seq.peak_time_uncertainty_ms === "number" && Math.abs(seq.latency_hip_to_shoulder_ms) <= seq.peak_time_uncertainty_ms);
      const labels = {
        agree: "双视角一致 · 未验证",
        disagree: "双视角冲突 · 需复核",
        single_view: "单视角参考 · 未验证",
        unavailable: "证据不足",
        legacy_single_view: "历史单视角 · 未验证",
      };
      let label = labels[cross.status] || "未验证 · 需复核";
      let badgeClass = "unvalidated";
      const reg = seq.cadence_regularized_reference;
      const hasRegRef = cross.status === "unavailable"
        && cross.reason === "cadence_sensitive_peak"
        && reg
        && typeof reg.latency_hip_to_shoulder_ms === "number"
        && Number.isFinite(reg.latency_hip_to_shoulder_ms);
      if (hasRegRef) {
        badgeClass = "cadence_sensitive";
        const regHasCand = reg.racket_candidate_peak_frame != null || reg.candidate_latency_shoulder_to_racket_ms != null;
        label = "等帧率参考 · 已抑制PTS抖动";
        if (reg.racket_peak_frame == null) {
          label += regHasCand ? " · 含候选拍峰" : " · 缺拍峰";
        }
      } else if (cross.status === "unavailable" && cross.reason === "cadence_sensitive_peak") {
        label = "短时间间隔敏感 · 暂停判定";
        badgeClass = "cadence_sensitive";
      } else if (unresolved) {
        label = "先后难以分辨" + (cross.status === "single_view" ? " · 单视角" : "");
      } else if (qualified && ["OPTIMAL", "ACCEPTABLE", "DISCONNECTED"].includes(seq.sequence_quality)) {
        label = {OPTIMAL: "时序符合已校准规则", ACCEPTABLE: "时序基本符合规则", DISCONNECTED: "时序需复核"}[seq.sequence_quality];
        badgeClass = seq.sequence_quality === "DISCONNECTED" ? "disconnected" : "optimal";
      }
      const hasCandidateRacket = seq.racket_candidate_peak_frame != null || seq.candidate_latency_shoulder_to_racket_ms != null;
      if (!hasRegRef && seq.racket_peak_frame === null && (seq.latency_hip_to_shoulder_ms != null || seq.candidate_latency_hip_to_shoulder_ms != null)) {
        label += hasCandidateRacket ? " · 含候选拍峰" : " · 缺拍峰";
      }
      const intervals = [];
      if (hasRegRef) {
        intervals.push(`髋—肩(等帧率) ${reg.latency_hip_to_shoulder_ms > 0 ? "+" : ""}${reg.latency_hip_to_shoulder_ms.toFixed(1)} ms`);
        if (typeof reg.latency_shoulder_to_racket_ms === "number" && Number.isFinite(reg.latency_shoulder_to_racket_ms)) {
          intervals.push(`肩—拍(等帧率) ${reg.latency_shoulder_to_racket_ms > 0 ? "+" : ""}${reg.latency_shoulder_to_racket_ms.toFixed(1)} ms`);
        } else if (typeof reg.candidate_latency_shoulder_to_racket_ms === "number" && Number.isFinite(reg.candidate_latency_shoulder_to_racket_ms)) {
          intervals.push(`肩—拍(等帧率候选F${reg.racket_candidate_peak_frame ?? "—"}) ${reg.candidate_latency_shoulder_to_racket_ms > 0 ? "+" : ""}${reg.candidate_latency_shoulder_to_racket_ms.toFixed(1)} ms`);
        }
      } else {
        const hipVal = seq.latency_hip_to_shoulder_ms;
        const candHipVal = seq.candidate_latency_hip_to_shoulder_ms;
        if (typeof hipVal === "number" && Number.isFinite(hipVal)) {
          intervals.push(`髋—肩 ${hipVal > 0 ? "+" : ""}${hipVal.toFixed(1)} ms`);
        } else if (typeof candHipVal === "number" && Number.isFinite(candHipVal)) {
          intervals.push(`髋—肩(候选F${seq.candidate_hip_peak_frame ?? "—"}) ${candHipVal > 0 ? "+" : ""}${candHipVal.toFixed(1)} ms`);
        }
        const rktVal = seq.latency_shoulder_to_racket_ms;
        const candRktVal = seq.candidate_latency_shoulder_to_racket_ms;
        if (typeof rktVal === "number" && Number.isFinite(rktVal)) {
          intervals.push(`肩—拍 ${rktVal > 0 ? "+" : ""}${rktVal.toFixed(1)} ms`);
        } else if (typeof candRktVal === "number" && Number.isFinite(candRktVal)) {
          const candSpeed = typeof seq.racket_candidate_peak_speed === "number" ? ` @ ${seq.racket_candidate_peak_speed.toFixed(0)}px/s` : "";
          intervals.push(`肩—拍(候选F${seq.racket_candidate_peak_frame ?? "—"}) ${candRktVal > 0 ? "+" : ""}${candRktVal.toFixed(1)} ms${candSpeed}`);
        }
      }
      let explanation = hasRegRef
        ? "原始 PTS 存在极短帧间隔触发敏感审计，以上为按名义帧率等间隔规则化的诊断参考（未改写原始 PTS 审计记录）。"
        : "二维峰值参考；未验证结果不用于技术纠错。";
      if (unresolved) explanation = "峰值落在同帧或定位范围重叠，当前采样无法分辨真实先后；0 ms 不代表动作错误或真实同步。";
      if (typeof seq.sampling_interval_ms === "number") explanation += ` 采样间隔约 ${seq.sampling_interval_ms.toFixed(1)} ms。`;
      if (typeof seq.peak_time_uncertainty_ms === "number") explanation += ` 峰值定位范围约 ${seq.peak_time_uncertainty_ms.toFixed(1)} ms（非统计置信区间）。`;
      const peakReasons = {usable:"峰值可用", boundary_peak:"峰值在窗口边界", ambiguous_peak:"峰值过宽或多峰", discontinuous_evidence:"有效片段不连续", low_coverage:"有效覆盖不足", insufficient_samples:"有效样本不足", insufficient_motion:"未形成明确运动峰值", cadence_sensitive_peak:"峰值对短时间间隔敏感"};
      for (const [view, title] of [["front","正面"],["back","背面"]]) {
        const segments = seq.views?.[view]?.segments;
        if (segments) explanation += ` ${title}：髋 ${peakReasons[segments.hip?.status] || "证据不足"}；肩 ${peakReasons[segments.shoulder?.status] || "证据不足"}。`;
      }
      if (seq.racket_evidence) explanation += ` 球拍：${peakReasons[seq.racket_evidence.status] || "证据不足"}。`;
      if (seq.racket_candidate_peak_frame != null && seq.racket_peak_frame == null) {
        const candSpeedStr = typeof seq.racket_candidate_peak_speed === 'number' ? `${seq.racket_candidate_peak_speed.toFixed(1)} px/s` : '—';
        const candLatStr = typeof seq.candidate_latency_shoulder_to_racket_ms === 'number' ? `${seq.candidate_latency_shoulder_to_racket_ms > 0 ? '+' : ''}${seq.candidate_latency_shoulder_to_racket_ms.toFixed(1)} ms` : '—';
        explanation += ` 球拍候选峰值：第 ${seq.racket_candidate_peak_frame} 帧（速度 ${candSpeedStr}，候选肩—拍时差 ${candLatStr}，诊断性参考）。`;
      }
      for (const [key, title] of [["hip_to_shoulder","髋—肩"],["shoulder_to_racket","肩—拍"],["candidate_shoulder_to_racket","肩—拍(候选)"]]) {
        const range = seq.pair_timing?.[key]?.latency_range_ms;
        if (Array.isArray(range) && range.length === 2 && range.every(Number.isFinite)) explanation += ` ${title}时差范围 ${range[0]}～${range[1]} ms（非统计置信区间）。`;
      }
      return {label, badgeClass, intervals: intervals.join(" · ") || "暂无可用峰值间隔", explanation};
    }

    function observationReason(metric) {
      const reasons = metric.measurement_evidence?.reasons || [];
      if (reasons.includes("below_motion_resolution_guard")) return "无显著下蹲蓄力 (上移极微)";
      if (reasons.includes("contact_anchor_unconfirmed")) return "触球候选待确认";
      if (reasons.includes("path_endpoints_coincide")) {
        const drop = metric?.drop_depth_ratio ?? metric?.measurement_evidence?.fields?.drop_depth_ratio;
        return (drop === 0 || drop === "0") ? "平击推进 (无下沉提拉)" : "轨迹方向不明确";
      }
      if (reasons.includes("unstable_ankle_line")) return "动态步法跨步中";
      return "观测证据不足";
    }

    function qualifiedObservation(metric, field) {
      const evidence = metric.measurement_evidence || {};
      const qualification = evidence.fields?.[field] || evidence;
      return qualification.display_eligible === true ? metric[field] : null;
    }

    function measurementValue(value, unit = "") {
      const units = {image_plane_deg:"°（像面）", deg_360:"°", deg_2d:"°（二维）", deg:"°", ratio:"x", body_width:"投影躯干宽度"};
      const labels = {UNRESOLVED_AT_FRAME_RATE:"当前帧率下先后难辨",DISCONNECTED:"投影峰值顺序反向（待复核）",OPTIMAL:"投影峰值同序（未验证）"};
      const text = typeof value === "number" && Number.isFinite(value) ? value.toFixed(2).replace(/\.?0+$/, "") : (labels[value] ?? String(value ?? "—"));
      return escapeHtml(`${text} ${units[unit] ?? unit}`.trim());
    }

    function renderGroundReference(event) {
      const reference = event.ground_reference;
      if (!reference || typeof reference !== 'object') return '';
      const text = ['脚踝地面投影参考 · 着地未确认 · 不参与评分'];
      if (reference.application?.scope === 'camera_profile') text.push('机位共享标定：' + (reference.application.camera_binding?.stream_id || ''));
      if (reference.dimensions_measured !== true) text.push('尺寸待实测');
      const reasonLabels = {camera_geometry_not_confirmed:'当前画面四角尚未核对',source_binding_mismatch:'输入来源不匹配',source_image_size_mismatch:'原图尺寸不匹配',observation_coordinate_space_unverified:'观测坐标系未确认',mixed_calibration_versions:'窗口含不同标定版本',duplicate_source_frames:'窗口含重复源帧'};
      for (const key of Object.keys(reference.rejected_reasons || {})) if (reasonLabels[key]) text.push(reasonLabels[key]);
      for (const [key, label] of [['left_ankle','左脚踝'],['right_ankle','右脚踝']]) {
        const row = reference.feet?.[key] || {}, value = row.median_projection_difference_m;
        text.push(typeof value === 'number' && Number.isFinite(value) ? `${label}双视角投影差 ${value.toFixed(3)} m（${row.paired_frames}对）` : `${label}缺少合格双视角配对`);
        if (row.reasons?.corner_correspondence_not_confirmed) text.push('镜中四角实体对应尚未核对');
      }
      return `<p class="ground-reference" style="color:var(--muted);font-size:13px">${escapeHtml(text.join('；'))}</p>`;
    }

    const replayMetrics = {
      hip_shoulder_separation: ["转体与准备", "肩和髋怎么配合？", "引拍到头时先停一下。再慢放，看腰带和双肩各从哪一刻开始往前转。"],
      shoulder_turn: ["转体与准备", "准备时侧过身了吗？", "对比准备姿势和引拍末端，看前肩有没有转向来球。画面里的肩宽还受站位影响。"],
      shoulder_turn_change: ["转体与准备", "肩膀怎么带着球拍往前走？", "盯住两边肩头，从引拍看到击球。分清是转过身来，还是一侧肩膀抬高了。"],
      preparation_knee_flexion: ["转体与准备", "落脚后，膝盖怎么缓冲？", "停在最后一步落地时，看膝盖有没有顺势弯曲。再往后放，看什么时候开始伸腿。"],
      takeback_depth: ["转体与准备", "引拍收到哪里？", "在镜子里找持拍手离身体最远的一刻，再看手从哪里开始往前走。"],
      scapular_retraction: ["转体与准备", "两边肩头都看清了吗？", "正面看肩膀变窄时，对照镜子里的背影。先看清转身过程，别凭肩宽判断有没有夹背。"],
      arm_extension: ["击球与挥拍", "击球时手臂伸到哪里？", "停在球最靠近拍框的那一帧，看持拍肘还弯着多少。再放两三帧，看手臂往哪儿伸。"],
      contact_lateral_distance: ["击球与挥拍", "给挥拍留了多少空间？", "先找球和球拍最接近的一帧，看球离身体侧面有多远。下一拍用相似来球再比一次。"],
      racket_head_speed: ["击球与挥拍", "球快到拍上时，挥拍节奏怎样？", "只看触球前后几帧，跟踪球拍上的同一个点。画面移动速度不能换算成球速。"],
      racket_max_speed: ["击球与挥拍", "整拍哪一段挥得最快？", "回看速度峰值附近的原片，核对相邻帧跟踪的是不是同一支拍上的同一个点。"],
      brush_angle: ["击球与挥拍", "球拍从哪里挥向哪里？", "从球拍最低点放到球拍接近球的那一刻，看球拍往前走时怎样向上走。仅凭这条线看不出球的旋转。"],
      drop_depth_ratio: ["击球与挥拍", "球拍从低点抬了多少？", "分别停在球拍最低点和可能触球的那一刻，对照同一个测量点的高度。"],
      kinematic_sequence: ["击球与挥拍", "转髋、转肩和挥拍怎么衔接？", "把腰带、肩头和拍框各看一遍。相邻几帧分不清先后时，先看动作是否连贯。"],
      weight_transfer: ["支撑与回位", "挥拍时身体往哪边移？", "盯住胸口，从落脚看到挥拍，再看脚下支撑怎么变。只看横移距离，分不出哪只脚更用力。"],
      balance_drift: ["支撑与回位", "收拍后怎么站回去？", "从收拍放到下一步落地，看身体是跟着脚步回位，还是脚停了、上身还在晃。"],
      stance: ["支撑与回位", "击球前两脚怎么站？", "停在最后一步落地时，看看哪只脚靠前、两脚相隔多远，再看身体朝向。"],
      leg_drive: ["支撑与回位", "伸腿和起身配得上吗？", "盯住膝盖和腰带，看腿伸直时腰带是否跟着抬高。抬得高低不能说明蹬地力量。"],
    };

    function confidenceText(m) {
      if (m.source === "extended_biomechanics" || m.observability === "unvalidated_extended_proxy") return "原始参考 · 无置信度";
      const value = m.confidence;
      if (!Number.isFinite(value) || value < 0 || value > 1) return "置信度未提供";
      return "置信度 " + (value === 0 ? "0 · 仅供回看" : String(value));
    }

    function evidenceCoverage(ev) {
      const q = ev.quality_flags || {};
      const parts = [];
      for (const [key, name] of [["pose_frame_ratio","人体"],["racket_frame_ratio","球拍"],["ball_frame_ratio","网球"]]) {
        const v = q[key];
        if (Number.isFinite(v) && v >= 0 && v <= 1) parts.push(name+" "+Number((100*v).toFixed(1))+"%");
      }
      const n = q.ball_contact_window_frames, seen = q.ball_contact_window_detection_frames;
      const windowCount = Number.isInteger(n) && n > 0 && Number.isInteger(seen) && seen >= 0 && seen <= n
        ? `触球窗口检出球 ${seen}/${n} 帧` : "";
      return [parts.length ? "整拍检出帧占比 · "+parts.join("　") : "", windowCount].filter(Boolean).join("　|　");
    }

    function dimensionEvidenceHtml(ev) {
      const blocks = ev.scoring_blockers || [];
      if (!blocks.length || signedRatings(ev)) return "";
      if (isShadowEvent(ev)) return '<p class="evidence-note">空挥练习 · 仅保留动作记录，不评触球和五维成绩。</p>';
      const names = {shoulder_turn_change:"肩线变化", takeback_depth:"引拍位置", weight_transfer:"躯干横移",
        contact_lateral_distance:"击球横向距离", kinematic_sequence:"髋、肩和球拍的先后", balance_drift:"回位横移"};
      const metrics = new Map((ev.analysis_metrics || []).filter(m=>m.source !== "extended_biomechanics").map(m=>[m.key,m]));
      const prompts = {
        preparation:"停在前挥开始前，看转身和引拍是否已经完成。",
        positioning:"从最后一步落地看到击球，留意脚步调整后身体和球的间距。",
        contact:metrics.get("contact_lateral_distance")?.sample_count === 1
          ? "只有一个距离样本。逐帧核对球和拍框最近的位置，再用相似来球比较击球空间。"
          : "在球拍接近球时暂停，看球在身体哪一侧，肘部还有多少空间。",
        coordination:"分三遍看腰带、肩头和球拍，分不清先后时先不判断发力顺序。",
        recovery:"从收拍看到下一步，检查双脚和球拍是否回到准备位置。",
      };
      const pending = ev.human_contact_review !== "confirmed" && blocks.some(b=>b.reasons?.includes("contact_not_confirmed"));
      const coverage = evidenceCoverage(ev);
      const rows = blocks.map(b=>{
        const missing = new Set(b.missing_observations || []);
        const keys = [...new Set([...(b.observation_keys || []), ...missing])];
        const entries = keys.map(k=>{
          const m = metrics.get(k);
          const name = Object.hasOwn(names,k) ? names[k] : escapeHtml(m?.label || "相关观测");
          if (!m || missing.has(k) || m.value == null) return `<span class="evidence-missing">${name} · 缺少有效观测</span>`;
          const samples = Number.isInteger(m.sample_count) && m.sample_count >= 0 ? ` · ${m.sample_count} 个样本` : "";
          const limit = m.display_eligible === false ? " · 未通过观测检查" : m.display_eligible !== true ? " · 未核验" : "";
          return `<span>${name} · ${confidenceText(m)}${samples}${limit}</span>`;
        });
        return `<div class="dimension-evidence"><strong>${escapeHtml(b.label)}</strong><div>
          ${entries.join("") || "未记录分项置信度"}
          <p>${Object.hasOwn(prompts,b.dimension) ? prompts[b.dimension] : "对照原片核对动作。"}</p></div></div>`;
      });
      return `<details class="coach-evidence"><summary>教练五维评审 · 数据置信度与复核重点</summary>
        ${coverage ? `<p class="frame-coverage">${coverage}</p>` : ""}
        <p class="evidence-note">${pending ? "触球待教练确认。检出球不代表已经触球。" : ""}置信度（0–1）反映观测质量，不能当作准确概率或动作得分。部分指标按规则固定为 0。自动评分标准待标定，五维由教练评定。</p>
        ${rows.join("")}</details>`;
    }

    function renderEventMeasurements(event, expanded = false) {
      const rows = event.analysis_metrics || [];
      const ground = renderGroundReference(event);
      if (!rows.length) return ground;
      const groups = new Map();
      for (const m of rows) {
        const [group, question, cue] = Object.hasOwn(replayMetrics, m.key) ? replayMetrics[m.key] :
          ["其他观测", "这段动作看清了吗？", "对照同一动作的原片和采样帧，先核对追踪点是否连续。"];
        if (!groups.has(group)) groups.set(group, []);
        const samples = Number.isInteger(m.sample_count) ? ` · ${m.sample_count} 个样本` : "";
        const status = m.display_eligible === false ? "未通过观测检查" :
          m.display_eligible !== true ? "观测未验证" : m.accuracy_validated === true ? "准确性已验证" : "可观测 · 准确性未验证";
        groups.get(group).push(`<div class="telemetry-cell">
          <strong>${question}</strong>
          <div class="metric-reading"><span class="t-label">${escapeHtml(m.label || m.key)}</span> <span class="t-val">${measurementValue(m.value, m.unit)}</span></div>
          <span>${cue}</span>
          <small title="${escapeHtml((m.source_frames || []).join(', '))}">${confidenceText(m)}${samples}<br>${escapeHtml(m.method_label || "观测参考")} · ${status} · ${m.coach_eligible ? "需复核" : "不用于纠错"}</small>
        </div>`);
      }
      return ground + `<details class="event-measurements"${expanded ? " open" : ""}><summary>全部分析指标 · 教练解读（${rows.length} 项）</summary>
        <p>先选一个问题，慢放看一遍，再用下一拍做对照。卡片看整拍或某个阶段，视频下方看单帧。置信度反映观测质量，不是准确概率，不计分。</p>
        ${Array.from(groups, ([name, cells]) => `<h4>${name}</h4><div class="metric-replay-grid">${cells.join("")}</div>`).join("")}</details>`;
    }

    function localReplayHtml(ev) {
      if (isShadowEvent(ev)) return "";
      const flags = ev.quality_flags || {};
      const ids = (flags.ball_contact_window_frame_ids || []).filter(Number.isInteger);
      const n = flags.ball_contact_window_frames, seen = flags.ball_contact_window_detection_frames;
      const hints = [];
      if (ev.human_contact_review !== "confirmed" && Number.isInteger(ev.contact_frame) && ev.contact_frame >= 0) {
        const range = ids.length && ids.includes(ev.contact_frame) ? `F${Math.min(...ids)}–${Math.max(...ids)}` : `F${ev.contact_frame} 前后`;
        hints.push(`慢放 ${range}，核对球与拍框是否在 F${ev.contact_frame} 附近靠近再分开。`);
        if (Number.isInteger(n) && n > 0 && Number.isInteger(seen) && seen >= 0 && seen <= n)
          hints.push(`窗口内 ${seen}/${n} 帧检出球，触球仍待确认。`);
      }
      if (flags.warnings?.includes("source_end_without_settle_confirmation"))
        hints.push("录像结束前未确认回位完成，暂不判断回位快慢。");
      return hints.length ? `<div class="coach-detail">${hints.join("")}</div>` : "";
    }

    function renderMeasurementSummary(rows) {
      if (!rows.length) return "";
      const metricKinds = new Set(rows.map(m => m.key)).size;
      return `<details class="session-measurements" open style="margin-top:16px"><summary>观测统计 · ${rows.length}行 / ${metricKinds}种指标</summary>
        <p style="font-size:12px;color:var(--muted)">排除空挥，每行按动作类型、单位和观测方法分组，同一指标可能有多行。显示中位数与范围；缺失值不补零。指标种类数不代表独立验证或评分维度数量。</p>
        <div style="overflow:auto"><table style="width:100%;font-size:12px;text-align:left;border-spacing:10px">
          <thead><tr><th>动作</th><th>指标</th><th>中位数 / 分类计数</th><th>范围</th><th>有数据事件</th></tr></thead><tbody>
          ${rows.map(m => `<tr><td>${escapeHtml(m.stroke_type)}</td><td title="${escapeHtml(m.observability || '')}">${escapeHtml(m.label)}<small style="display:block;color:var(--muted)">${escapeHtml(m.method_label || "观测参考")}</small></td>
          <td>${m.median != null ? measurementValue(m.median,m.unit) : escapeHtml(Object.entries(m.categories || {}).map(([k,v])=>`${k}: ${v}次`).join(" · "))}</td>
          <td>${m.min != null ? `${measurementValue(m.min,m.unit)}–${measurementValue(m.max,m.unit)}` : "—"}</td><td>${m.count}/${m.total_events}</td></tr>`).join("")}
        </tbody></table></div></details>`;
    }

    let visibleSwingLimit = 20;

    function astraReviewHtml(ev) {
      // Only the published revision carries active coaching. Never revive a superseded draft.
      const coach = ev.astra_coaching;
      if (!coach?.dimensions || isShadowEvent(ev)) return "";
      const labels = {preparation:"准备与引拍", positioning:"移动到位", contact:"击球位置",
        coordination:"身体协调", recovery:"随挥回位"};
      const keys = Object.keys(labels).filter(k => coach.dimensions[k]?.observation);
      if (!keys.length) return "";
      const focus = keys.includes(coach.focus) ? coach.focus : null;
      const observation = key => {
        const d = coach.dimensions[key];
        const frames = (d.evidence || []).filter(Number.isInteger).map(n => "F"+n).join(" ");
        return `<p><b>${labels[key]}</b> ${escapeHtml(d.observation)} <small>${frames}</small></p>`;
      };
      const sid = activeDisplayedSessionId || selectedSessionId || ev.session_id;
      const link = sid && Number.isInteger(ev.astra_case) ?
        `<a href="/astra?session_id=${encodeURIComponent(sid)}&amp;case=${ev.astra_case}">查看复核原片 ↗</a>` : "";
      const rest = keys.filter(k => k !== focus);
      return `<section class="astra-swing-review">
        <header><strong>GPT-6.3 Astra · 赛后复核</strong>${link}</header>
        ${focus ? observation(focus) : ""}
        ${coach.drill ? `<p><b>下一组怎么练</b> ${escapeHtml(coach.drill)}</p>` : ""}
        ${coach.check ? `<p><b>复测标准</b> ${escapeHtml(coach.check)}</p>` : ""}
        ${coach.limitation ? `<p class="review-limit">判断限制 · ${escapeHtml(coach.limitation)}</p>` : ""}
        ${rest.length ? `<details><summary>其余观察与证据帧（${rest.length} 项）</summary>${rest.map(observation).join("")}</details>` : ""}
      </section>`;
    }

    function remoteCoachHtml(ev) {
      const result = ev.llm_advice || ev.deepseek_advice;
      if (!result) return "";
      const label = result.source === "astra_sidecar" ? "GPT-6.3 Astra" : "DeepSeek";
      const reasons = {missing_api_key:"未配置密钥，未发送", evidence_rejected:"建议未通过证据核查",
        provider_error:"请求超时或响应异常", stale_request:"排队超时，未发送",
        session_closed:"场次结束时仍在排队，未发送", astra_backlog:"队列已满，未发送", deepseek_backlog:"队列已满，未发送"};
      const categories = {review:"回看建议", capture:"拍摄建议", technique:"动作建议", positive:"值得保持"};
      const ready = result.status === "ready" && result.message;
      const status = ready ? categories[result.category] || "模型反馈" :
        result.status === "pending" ? "正在分析…" : result.status === "failed" ? "无可用反馈" : "未获得反馈";
      const message = ready ? result.message : result.status === "pending" ? "" :
        (reasons[result.reason] || "旁路暂不可用") + (ev.astra_coaching ? "。赛后复核见上方。" : "，保留本地结果");
      const latency = result.total_latency_ms ?? result.latency_ms;
      const frames = (result.evidence_frames || []).filter(Number.isInteger).map(n=>"F"+n).join(" ");
      const guide = ready && result.replay_guide;
      const anchors = guide ? (guide.frames || []).filter(Number.isInteger).map(f => "F"+f).join("、") : "";
      return `<div class="swing-coach-box remote-advice"><span class="coach-label">${label} · 旁路（实时）</span>
        <b>${escapeHtml(status)}${guide ? " · "+escapeHtml(guide.title) : ""}</b>
        <small>${frames ? "引用 "+frames : ""} ${latency>0 ? Number(latency)+" ms" : ""}</small>
        ${message ? `<div class="coach-detail">${escapeHtml(message)}</div>` : ""}
        ${guide ? `<div class="coach-detail replay-guide"><b>本地回看提示</b> ${anchors ? anchors+" · " : ""}${escapeHtml(guide.action)}<br><b>复测时看</b> ${escapeHtml(guide.check)}</div>` : ""}</div>`;
    }

    function signedRatings(ev) {
      const score = ev.human_practice_score;
      if (isShadowEvent(ev) || ev.event_revision_source !== "manual" || ev.human_contact_review !== "confirmed" ||
          score?.status !== "coach_confirmed" || score.method !== "coach_manual") return null;
      const keys = ["preparation", "positioning", "contact", "coordination", "recovery"];
      const values = keys.map(k => score.ratings?.[k]);
      if (!values.every(n => Number.isInteger(n) && n >= 1 && n <= 5) ||
          score.score !== values.reduce((a,b)=>a+b,0) * 4) return null;
      return values;
    }

    function reviewEvidenceHtml(ev) {
      const values = signedRatings(ev);
      if (!values) {
        const contact = isShadowEvent(ev) ? "空挥 · 不计分" :
          ev.human_contact_review === "confirmed" ? "已确认触球" :
          ev.human_contact_review === "uncertain" ? "触球看不清" : "触球待核对";
        return `<div class="radar-box review-evidence"><b>${contact}</b>
          <small>${isShadowEvent(ev)?"保留动作记录":"尚无正式五维评分"}</small></div>`;
      }
      return `<div class="radar-box review-evidence"><b>教练签分 · 5 分制</b>
        ${["准备与引拍","移动到位","击球位置","身体协调","随挥回位"].map((label,i)=>
          `<div><span>${label}</span><meter min="0" max="5" value="${values[i]}"></meter>${values[i]}</div>`).join("")}</div>`;
    }

    function stanceDepthHtml(event) {
      const d = event.player_depth;
      if (!d || d.contact_frame !== event.contact_frame || !Number.isSafeInteger(d.contact_frame)) return "";
      const distance = Number.isFinite(d.player_y_m) && Number.isFinite(d.distance_to_mirror_m)
        ? "相机纵深 " + d.player_y_m.toFixed(2) + " m · 距镜 " + d.distance_to_mirror_m.toFixed(2) + " m"
        : "双鞋前缘未通过检查，站位留空";
      return '<div class="racket-estimate">F' + d.contact_frame + ' 站位估算 · ' + distance +
        ' · 双鞋前缘中点，着地未核实</div>';
    }

    function racketSpeedHtml(speed, ground) {
      const point = kind => kind === "sweet_spot_7pt" ? " · 甜点" :
        kind === "head_top_7pt" ? " · 拍头顶点" : kind === "raw_racket_box_center" ? " · 拍框中心" : "";
      const frame = n => Number.isSafeInteger(n) && n >= 0 ? " F" + n : "";
      const valid = n => Number.isFinite(n) && n >= 0;
      const peak = valid(speed.max_px_s) ? speed.max_px_s.toFixed(0) : "—";
      const peakPoint = point(speed.max_measurement_point) + frame(speed.max_frame_id);
      const contact = valid(speed.contact_px_s);
      const legacy = !ground && !speed.status && !speed.ground_calibration_state && !speed.ground_calibration_sha256;
      let image;
      if (contact || valid(speed.contact_window_px_s)) {
        const label = contact ? "候选触球帧" + point(speed.measurement_point) :
          "触球窗口峰值" + (speed.max_measurement_point ? point(speed.measurement_point) : "") +
          frame(speed.contact_window_frame_id);
        image = (contact ? speed.contact_px_s : speed.contact_window_px_s).toFixed(0) +
          " <small>px/s · " + label + "<br>事件峰值 " + peak + " px/s" + peakPoint + "</small>";
      } else if (valid(speed.max_px_s)) {
        image = peak + " <small>px/s · 事件峰值" + peakPoint + "（触球窗口无有效速度" +
          (legacy ? " · km/h 未标定" : "") + "）</small>";
      } else {
        image = "未观测";
      }
      if (speed.fixed_measurement_point && Number.isInteger(speed.interval_count) && Number.isInteger(speed.sample_count)) {
        const crop = speed.input_region_policy === "offline_front_sweet_spot_v1";
        const name = speed.fixed_measurement_point === "sweet_spot_7pt" ?
          (crop ? "正面裁切 · 固定甜点" : "固定甜点") : "固定拍框中心代理";
        const excluded = Object.values(speed.time_exclusions || {}).filter(Number.isSafeInteger).reduce((a,b) => a+b,0);
        image += "<br><small>" + name + " · 有效 " + speed.sample_count + "/" + speed.interval_count +
          " 段" + (excluded ? " · 时间异常 " + excluded + " 段" : "") + "</small>";
        const edge = Array.isArray(speed.region_edge_frames) ? speed.region_edge_frames.filter(Number.isSafeInteger) : [];
        if (crop && edge.length) image += "<br><small>候选框触及裁切边缘 · 请核对 F" +
          edge.slice(0, 3).join("、F") + (edge.length > 3 ? " 等" : "") + "</small>";
      } else if (speed.measurement_policy === "image_motion_v2_source_identity") {
        image += "<br><small>历史算法 · 未筛查局部帧间隔，测量点可能变化</small>";
      }
      // Only use this event's frozen estimate. The camera currently selected
      // in the panel may be unrelated to the session being viewed.
      if (legacy) return {image, estimate: ""};
      const rejection = Object.keys(ground?.rejected_reasons || {})[0];
      const state = rejection || (ground?.dimensions_measured === false ? "dimensions_not_measured" :
        speed.ground_calibration_state);
      const audit = speed.geometry_audit;
      const seven = audit?.model === "fixed_pitch_seven_point_v1";
      const cameraNote = seven && [audit.camera_height_m, audit.camera_pitch_deg, audit.max_reprojection_px,
        audit.tolerance_px].every(valid) ? "七点模型 · 相机高 " + audit.camera_height_m.toFixed(2) +
        " m · 下俯 " + audit.camera_pitch_deg.toFixed(2) + "° · 最大重投影误差 " +
        audit.max_reprojection_px.toFixed(2) + " px（门限 " + audit.tolerance_px + " px）。" : "";
      const projected = ["homography_height_debiased", "ground_homography_calibrated",
        "homography_ground_calibrated"].includes(speed.status);
      const hasMatrix = /^[a-f0-9]{64}$/i.test(speed.ground_calibration_sha256 || "");
      const estimates = [];
      if (projected && (!seven || audit.eligible === true) && hasMatrix && (!state || state === "eligible")) {
        if (contact && valid(speed.contact_kmh)) {
          const value = speed.contact_kmh_at_limit ? "达到模型上限" : "约 " + speed.contact_kmh.toFixed(1) + " km/h";
          estimates.push("候选触球帧 <b>" + value + "</b>" + point(speed.measurement_point));
        }
        if (valid(speed.max_kmh)) {
          const value = speed.max_kmh_at_limit ? "达到模型上限" : "约 " + speed.max_kmh.toFixed(1) + " km/h";
          estimates.push("事件峰值 <b>" + value + "</b>" + point(speed.max_kmh_measurement_point) + frame(speed.max_kmh_frame_id));
        }
      }
      if (estimates.length) {
        const geometry = speed.max_kmh_geometry_assumptions || speed.geometry_assumptions || {};
        const heights = geometry.height_source === "assumed_same_height" &&
          valid(geometry.camera_height_m) && valid(geometry.racket_height_m)
          ? (seven ? "按测量点等高 " : "按相机高 " + geometry.camera_height_m + " m、测量点等高 ") + geometry.racket_height_m + " m 估算。" : "";
        const description = speed.status === "homography_height_debiased" ? "水平投影速度" : "按地面投影估算的速度";
        const profile = ground?.application?.profile_id;
        const origin = seven ? cameraNote : /^[a-f0-9]{64}$/i.test(profile || "") ? "本场使用机位共享标定 " + profile.slice(0,8) + "。" : "";
        const missing = !contact && speed.contact_time_basis === "racket_identity_changed"
          ? "候选触球帧与前一帧的球拍或测量点不一致，无法计算该帧速度。" : "";
        return {image, estimate: '<details class="racket-estimate"><summary>球拍几何估算 · ' +
          estimates.join("　") + ' · 未独立验证</summary>' + missing + origin + heights + description +
          '仅供参考，不参与评分。像素速度和投影速度的峰值可能出现在不同帧。</details>'};
      }
      const reasons = {
        camera_geometry_not_confirmed: "当前原图四角和机位还未确认",
        dimensions_not_measured: "场地宽长还未实测",
        source_image_size_mismatch: "原图尺寸与标定不符",
        source_binding_mismatch: "原片与标定来源不符",
        source_frame_mismatch: "标定记录和源帧不一致",
        application_binding_mismatch: "机位标定与输入不符",
        mixed_applications: "标定来源不一致",
        mixed_calibrations: "标定版本不一致",
        calibration_id_mismatch: "标定内容与版本不符",
        calibration_matrix_mismatch: "投影矩阵与原图四角不符",
        calibration_coordinate_space_mismatch: "标定坐标系与原图不符",
        camera_geometry_hash_mismatch: "本场机位快照校验失败",
        camera_geometry_mismatch: "机位几何与标定快照不符",
        invalid_calibration_snapshot: "标定快照无效",
        outside_calibrated_footprint: "测量点超出该高度对应的标定范围",
        projection_model_inconsistent: seven ? "七点重投影误差超过门限" : "已载入地面标定，四角与假设相机模型不符",
        projection_model_unavailable: "无法核对相机模型与地面四角",
        invalid_projection_height: "请核对相机与测量点高度",
        inconsistent_projection_height: "两帧测量点不满足等高假设",
        missing_projection_height: "缺少测量点高度",
        estimated_time_not_a_speed_measurement: "仅有估计时间，不能换算拍速",
        missing_calibration_snapshot: "本场缺少标定快照",
        uncalibrated: "本场分析未使用地面标定。已导入标定的原片需重新分析"
      };
      const reason = (hasMatrix || ground) && (!state || state === "eligible" || state === "uncalibrated")
        ? "已载入地面标定，本拍无有效的投影速度"
        : reasons[state || speed.status] || "本场没有可用的标定证据";
      const outside = speed.outside_footprint_count;
      const bounds = Number.isSafeInteger(outside) && outside > 0 && state !== "outside_calibrated_footprint"
        ? "。另有 " + outside + " 段超出该高度对应的标定范围" : "";
      return {image, estimate: '<div class="racket-estimate">无法估算 km/h · ' + escapeHtml(cameraNote + reason + bounds) + '</div>'};
    }

    function buildSwingCardHtml(ev) {
        const eid = ev.event_id;
        const isShadow = isShadowEvent(ev);
        const cardClass = isShadow ? "swing-item-card is-shadow-card" : "swing-item-card";
        const strokeType = ev.stroke_type || "Swing";
        const strokeText = strokeType === "Forehand" ? "正手 (Forehand)" : (strokeType === "Backhand" ? "反手 (Backhand)" : strokeType);
        const score = signedRatings(ev) ? ev.human_practice_score.score : "—";
        const badgeClass = isShadow ? "badge-shadow" : (score === "—" ? "badge-provisional" : "badge-signed");
        const badgeText = isShadow ? "空挥试拍 · 无来球" : (score === "—" ? "诊断参考 · 待教练评分" : `教练签署 · ${score}分`);

        const ext = ev.extended_biomechanics || {};
        const blockersHtml = dimensionEvidenceHtml(ev);
        const speed = racketSpeedHtml(ext.racket_head_speed || {}, ev.ground_reference);
        
        const brush = ext.brush_angle || {};
        const brushAngle = qualifiedObservation(brush, 'low_to_high_angle_deg');
        const riseRatio = qualifiedObservation(brush, 'drop_depth_ratio');
        let brushDirection = "";
        if (brushAngle != null) {
          brushDirection = `${brushAngle >= 0 ? "+" : ""}${brushAngle}°`;
        } else if (riseRatio === 0) {
          brushDirection = "平击推进 (无下沉提拉)";
        } else {
          brushDirection = escapeHtml(observationReason(brush));
        }
        const brushText = `${brushDirection}<small> · 上升比 ${riseRatio != null ? escapeHtml(String(riseRatio)) + "x" : "未观测"}</small>`;

        const seqMetric = ev.kinematic_sequence_metric || {};
        const seq = ev.kinematic_sequence || ext.kinematic_sequence || {};
        const seqDisplay = kinematicDisplay(seq, seqMetric);

        const leg = ext.leg_drive || {};
        const hipRise = qualifiedObservation(leg, 'drive_px');
        let legText = "";
        if (hipRise != null) {
          legText = `${hipRise} <small>px · 像面髋中心</small>`;
        } else if (leg?.measurement_evidence?.reasons?.includes("below_motion_resolution_guard")) {
          legText = `上移幅度低于分辨范围 <small>· 暂不判断蹬地</small>`;
        } else {
          legText = escapeHtml(observationReason(leg));
        }

        const advices = ev.coach_advices || [];
        const coachHtml = advices.length > 0 ? `
          <div class="swing-coach-box">
            <span class="coach-label">本地规则 · 教练提示</span>
            ${advices.map(a => `<span class="coach-pill">🎯 ${escapeHtml((a.code === "insufficient_technique_evidence" && ev.local_review_priority) || a.message || a.code)}</span>`).join("")}
            ${localReplayHtml(ev)}
          </div>
        ` : (isShadow ? `
          <div class="swing-coach-box" style="background: rgba(255,255,255,0.02); border-color: rgba(255,255,255,0.06);">
            <span class="coach-label" style="color: var(--muted);">提示</span>
            <span class="coach-pill" style="color: var(--muted); font-size: 11px;">空挥试拍（未检测到触球）· 已免除纠错建议以保持诊断纯净</span>
          </div>
        ` : "");

        const freezeUrl = ev.impact_freeze_url || "";
        const clipUrl = ev.clip_url || "";
        const isPlayerOpen = activeVideoPlayers.has(eid);

        return `
          <div class="${cardClass}" id="swing-card-${eid}">
            <div class="swing-header">
              <div class="swing-title">
                <strong>Event #${eid} · ${strokeText}</strong>
                <span class="badge-grade ${badgeClass}">${badgeText}</span>
              </div>
              <div class="swing-frames">
                第 ${ev.start_frame || 0}–${ev.end_frame || 0} 帧 (触球候选 ${ev.contact_frame ?? "—"}F)
              </div>
            </div>

            ${blockersHtml}
            <div class="swing-telemetry-container">
              <div class="swing-telemetry-grid">
                <div class="telemetry-cell">
                  <span class="t-label">球拍测量点像素速度</span>
                  <span class="t-val">${speed.image}</span>
                </div>
                <div class="telemetry-cell">
                  <span class="t-label">球拍像面轨迹 / 上升比</span>
                  <span class="t-val">${brushText}</span>
                </div>
                <div class="telemetry-cell">
                  <span class="t-label">动力链峰值时序 · 二维参考</span>
                  <span class="t-val" title="${escapeHtml(seqDisplay.explanation)}">
                    <span class="badge-seq ${seqDisplay.badgeClass}">${escapeHtml(seqDisplay.label)}</span>
                    <small>${escapeHtml(seqDisplay.intervals)}</small>
                  </span>
                  <details><summary>查看各段证据与时差范围</summary><small>${escapeHtml(seqDisplay.explanation)}</small></details>
                </div>
                <div class="telemetry-cell">
                  <span class="t-label">髋部像面上移</span>
                  <span class="t-val">${legText}</span>
                </div>
              </div>
              ${reviewEvidenceHtml(ev)}
            </div>
            ${speed.estimate}
            ${stanceDepthHtml(ev)}

            ${astraReviewHtml(ev)}
            ${renderEventMeasurements(ev)}
            ${coachHtml}
            <div class="remote-slot">${remoteCoachHtml(ev)}</div>

            <div class="swing-media-row">
              ${freezeUrl ? `
                <div class="media-thumb-box" title="点击放大触球定格" onclick="showFreezeModal('${freezeUrl}')">
                  <img src="${freezeUrl}" class="freeze-thumb" alt="触球定格">
                  <span class="thumb-tag">触球定格 🔍</span>
                </div>
              ` : ""}
              ${clipUrl ? `
                <button class="button play-clip-btn" type="button" onclick="toggleClipPlayer(${eid}, '${clipUrl}')">
                  ▶ 行内慢放
                </button>
                <button class="button" style="font-size: 11px; padding: 6px 12px; background: rgba(0, 240, 255, 0.12); border: 1px solid var(--blue); color: var(--text); cursor: pointer;" type="button" onclick="openClipModal(${eid}, '${clipUrl}', '${escapeHtml(strokeText)}', '${score}')">
                  ⛶ 全屏弹窗复盘
                </button>
              ` : ""}
            </div>

            <div class="inline-clip-player" id="clip-player-${eid}" ${isPlayerOpen ? "" : "hidden"}>
              <video controls loop playsinline class="clip-video-el" src="${isPlayerOpen ? clipUrl : ""}"></video>
              <div class="player-controls-bar">
                <span>慢放倍速：</span>
                <button class="btn-speed active" type="button" onclick="setSpeed(this, ${eid}, 1.0)">1.0x 正常</button>
                <button class="btn-speed" type="button" onclick="setSpeed(this, ${eid}, 0.5)">0.5x 慢放</button>
                <button class="btn-speed" type="button" onclick="setSpeed(this, ${eid}, 0.25)">0.25x 极慢</button>
                <span style="margin: 0 4px;">|</span>
                <button class="btn-frame" type="button" onclick="stepFrame(${eid}, -0.04)">⏮ -1帧</button>
                <button class="btn-frame" type="button" onclick="stepFrame(${eid}, +0.04)">+1帧 ⏭</button>
              </div>
            </div>
          </div>
        `;
    }

    function renderSwingsFeed(events) {
      const emptyEl = $("swings-empty");
      const listEl = $("swings-feed-list");
      const badgeEl = $("swings-count-badge");
      if (!listEl) return;

      const allEvents = events || [];
      const validEvents = allEvents.filter(ev => !isShadowEvent(ev));
      const shadowCount = allEvents.length - validEvents.length;
      const displayEvents = filterOnlyValidSwings ? validEvents : allEvents;

      if (badgeEl) {
        if (filterOnlyValidSwings) {
          badgeEl.textContent = `${validEvents.length} 次挥拍候选`;
          if (shadowCount > 0) {
            badgeEl.title = `共检测到 ${allEvents.length} 次挥拍，已自动过滤 ${shadowCount} 次空挥试拍`;
          } else {
            badgeEl.removeAttribute("title");
          }
        } else {
          badgeEl.textContent = `${allEvents.length} 次挥拍 (含空挥)`;
          badgeEl.removeAttribute("title");
        }
      }

      if (displayEvents.length === 0) {
        if (emptyEl) {
          emptyEl.hidden = false;
          if (allEvents.length > 0 && filterOnlyValidSwings) {
            emptyEl.innerHTML = `
              <strong>暂无有效实战击球</strong>
              <span>当前会话已自动过滤 ${shadowCount} 次空挥试拍。点击右上角“全部记录”可查看试拍动作，或在击球后查看针对性教练诊断。</span>
            `;
          } else {
            emptyEl.innerHTML = `
              <strong>暂无挥拍击球事件</strong>
              <span>启动流水线分析后，检测到的击球动作、高级遥测卡片与慢动作视频切片将在此处实时显示。</span>
            `;
          }
        }
        listEl.innerHTML = "";
        return;
      }

      if (emptyEl) emptyEl.hidden = true;

      const reversed = [...displayEvents].reverse();
      const sliced = reversed.slice(0, visibleSwingLimit);
      const targetIds = new Set(sliced.map(ev => `swing-card-${ev.event_id}`));

      Array.from(listEl.children).forEach(child => {
        if (child.id === "swing-load-more-wrap" || !targetIds.has(child.id)) {
          child.remove();
        }
      });

      sliced.forEach((ev, idx) => {
        const eid = ev.event_id;
        const cardId = `swing-card-${eid}`;
        // Late advice must not restart a clip or change its playback speed.
        const {llm_advice, deepseek_advice, ...localEvent} = ev;
        const cardHash = JSON.stringify(localEvent);
        const adviceHash = JSON.stringify(llm_advice || deepseek_advice || null);
        let cardEl = document.getElementById(cardId);

        if (!cardEl || cardEl.dataset.cardHash !== cardHash) {
          const tpl = document.createElement("template");
          tpl.innerHTML = buildSwingCardHtml(ev).trim();
          const newCard = tpl.content.firstElementChild;
          newCard.dataset.cardHash = cardHash;
          newCard.dataset.adviceHash = adviceHash;
          if (cardEl && cardEl.parentNode === listEl) {
            listEl.replaceChild(newCard, cardEl);
          } else {
            const refNode = listEl.children[idx] || null;
            listEl.insertBefore(newCard, refNode);
          }
          if (activeVideoPlayers.has(eid)) {
            newCard.querySelector(".clip-video-el")?.play().catch(() => {});
          }
        } else {
          if (cardEl.dataset.adviceHash !== adviceHash) {
            cardEl.querySelector(".remote-slot").innerHTML = remoteCoachHtml(ev);
            cardEl.dataset.adviceHash = adviceHash;
          }
          const refNode = listEl.children[idx] || null;
          if (cardEl !== refNode) {
            listEl.insertBefore(cardEl, refNode);
          }
        }
      });

      if (reversed.length > visibleSwingLimit) {
        const remaining = reversed.length - visibleSwingLimit;
        const moreWrap = document.createElement("div");
        moreWrap.id = "swing-load-more-wrap";
        moreWrap.style.cssText = "text-align:center; padding:12px 0 4px;";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn-clip";
        btn.textContent = `加载更早击球 (剩余 ${remaining} 拍)`;
        btn.onclick = () => {
          visibleSwingLimit += 20;
          renderSwingsFeed(latestRawEvents);
        };
        moreWrap.appendChild(btn);
        listEl.appendChild(moreWrap);
      }

    }

    if (typeof window !== "undefined") {
      window.pollSwings = pollSwings;
      window.loadSessionList = loadSessionList;
      window.initSessionHistorySelector = initSessionHistorySelector;
      window.jumpToSession = jumpToSession;
      if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initSessionHistorySelector);
      } else {
        initSessionHistorySelector();
      }
    }
