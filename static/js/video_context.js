// Per-upload state stays independent of the history player's assignment and shared camera settings.
function updateFileMotionLinks(id) {
  const path = "/static/file_motion.html";
  const header = $("header-file-motion"), sidebar = $("file-motion");
  header.href = id ? path + "?video_id=" + encodeURIComponent(id) : path;
  header.title = id ? "打开当前视频的三维动作分析" : "选择本地视频，离线分析三维动作";
  sidebar.hidden = !id;
  if (id) sidebar.href = header.href;
  else sidebar.removeAttribute("href");
}

function resetUpload() {
  state.uploadController?.abort();
  state.uploadController = null;
  $("retry-upload").hidden = true;
  $("video-upload-status").removeAttribute("data-error");
  if (location.search.includes("video_id=")) {
    const url = new URL(location.href);
    url.searchParams.delete("video_id");
    history.replaceState(null,"",url);
  }
  state.uploadGeneration = (state.uploadGeneration || 0) + 1;
  state.previewRequestId = (state.previewRequestId || 0) + 1;
  state.videoId = state.videoName = "";
  updateFileMotionLinks("");
  state.videoProfile = null;
  state.videoProfiles = [];
  state.matchingVideo = false;
  $("mapped_stream_id").value = "";
  $("mapped_stream_id").disabled = false;
  $("video-context").hidden = true;
  $("history-profile").replaceChildren(new Option("当前机位配置", ""));
  $("history-confirm").checked = false;
  $("video-player").value = "default";
  $("player-note").textContent = "";
  $("face-match").disabled = false;
  $("accept-match").hidden = true;
  $("video-upload-status").textContent = "选择录像后自动匹配历史标定";
  $("preview-image").hidden = true;
  $("preview-empty").hidden = false;
  $("preview-loading").classList.remove("visible");
  $("preview-button").disabled = false;
  if (roiEditorState.active) toggleRoiEditor(false);
  updateStreamMeta();
  return state.uploadGeneration;
}

async function uploadLocalVideo() {
  const file = $("local_video_file").files[0];
  const generation = resetUpload();
  if (!file) return;
  const note = $("video-upload-status");
  const controller = state.uploadController = new AbortController();
  const videoId = await uploadVideoFile(file, {
    note, retry:$("retry-upload"), signal:controller.signal, onToken:token=>{state.token = token;}
  });
  if (state.uploadController === controller) state.uploadController = null;
  if (!videoId || generation !== state.uploadGeneration) return;
  try {
    await matchUpload(videoId, file.name);
  } catch (error) {
    if (generation === state.uploadGeneration) {
      note.textContent = file.name + " · 已上传，预览未完成，请刷新预览";
    }
  }
}

function populateVideoPlayers(players) {
  const sel = $("video-player"), before = sel.value;
  sel.replaceChildren(new Option("待归属", "default"));
  for (const p of players) {
    if (p.player_id !== "default") sel.add(new Option(p.display_name, p.player_id));
  }
  if (Array.from(sel.options).some(o => o.value === before)) sel.value = before;
}

async function matchUpload(id, name) {
  const generation = state.uploadGeneration;
  state.videoId = id;
  state.videoName = name;
  updateFileMotionLinks(id);
  state.matchingVideo = true;
  $("mapped_stream_id").disabled = true;
  $("video-upload-status").textContent = name + " · 正在比对原片和历史画面…";
  try {
    const response = await api("/api/video/context", {method:"POST", body:JSON.stringify({video_id:id})});
    const result = await response.json();
    if (generation !== state.uploadGeneration) return;
    state.videoProfiles = result.profiles;
    for (const p of result.profiles) {
      const match = p.exact ? "同一原片 · " : p.aligned ? "同景 · " : "";
      $("history-profile").add(new Option(match + p.label + " · " + p.date, p.key));
    }
    $("history-profile").value = result.suggested || "";
    state.noMatch = result.ambiguous ? "多个标定吻合，请手选并核对预览。" : "可手选历史标定。全画幅模式不启用镜面双视角。";
    if (result.player_id && Array.from($("video-player").options).some(o => o.value === result.player_id)) {
      $("video-player").value = result.player_id;
      $("player-note").textContent = "沿用同一原片的学员，可手动更改。";
    } else if (result.owner_conflict) {
      $("player-note").textContent = "同一原片有不同归属，请手动选择。";
    }
  } catch (e) {
    if (generation !== state.uploadGeneration) return;
    state.noMatch = "匹配失败，已清除旧机位。" + e.message;
  }
  if (generation !== state.uploadGeneration) return;
  state.matchingVideo = false;
  $("video-upload-status").textContent = name + " · 已就绪";
  $("mapped_stream_id").disabled = false;
  $("video-context").hidden = false;
  await applyVideoProfile();
}

async function applyVideoProfile() {
  const profile = state.videoProfiles?.find(p => p.key === $("history-profile").value);
  state.videoProfile = profile || null;
  const camera = $("mapped_stream_id");
  if (profile) camera.value = profile.stream_id;
  if (camera.value) $("roi_enabled").checked = true;
  $("history-check").hidden = !profile;
  $("history-confirm").checked = false;
  $("history-confirm").disabled = true;
  const note = $("history-note");
  if (profile) {
    const reason = profile.exact ? "原片相同" : profile.aligned ? "同景匹配 · " + profile.aligned + " 个特征点吻合" : "手选历史标定";
    note.textContent = reason + (profile.mirror_view?.mask_polygon?.length ? " · 含人像遮罩" : " · 未配置人像遮罩");
  } else {
    note.textContent = camera.value ? "使用该机位当前配置，请核对预览。" : state.noMatch;
  }
  updateStreamMeta();
  if (state.videoId) {
    $("preview-image").hidden = true;
    if (roiEditorState.active) await toggleRoiEditor(false);
    await refreshPreview(false, false);
  }
}

function initVideoContext() {
  $("local_video_file").onchange = uploadLocalVideo;
  $("retry-upload").onclick = uploadLocalVideo;
  $("history-profile").onchange = applyVideoProfile;
  $("video-player").onchange = () => {
    $("player-note").textContent = "";
    $("accept-match").hidden = true;
  };
  $("face-match").onclick = async () => {
    if (!window.confirm("仅本次在本机比对该录像和已设头像的学员参考录像。请确认已获相关人员授权。人脸特征不保存，建议需手动采用。")) return;
    const generation = state.uploadGeneration;
    const note = $("player-note"), button = $("accept-match");
    button.hidden = true;
    $("face-match").disabled = true;
    note.textContent = "正在本机比对参考录像…";
    try {
      const response = await api("/api/video/face-suggestion", {method:"POST",
        body:JSON.stringify({video_id:state.videoId,consent:true})});
      const result = await response.json();
      if (generation !== state.uploadGeneration) return;
      const match = Array.from($("video-player").options).find(o => o.value === result.player_id);
      note.textContent = match ? "核对后再采用，仅影响本次分析。" : result.message || "请手动选择学员。";
      if (match) {
        button.textContent = "采用建议 · " + match.textContent;
        button.hidden = false;
        button.onclick = () => {
          $("video-player").value = match.value;
          button.hidden = true;
          note.textContent = "本次已选 " + match.textContent;
        };
      }
    } catch (e) {
      if (generation === state.uploadGeneration) note.textContent = e.message;
    } finally {
      if (generation === state.uploadGeneration) $("face-match").disabled = false;
    }
  };
}
