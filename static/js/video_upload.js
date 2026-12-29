"use strict";

// Both the workbench and the standalone 3D picker upload to the local service.
async function uploadVideoFile(file, {note, retry, signal, onToken}) {
  retry.hidden = true;
  note.removeAttribute("data-error");
  const suffix = /\.(mp4|mov|mkv|avi|webm|m4v)$/i.exec(file.name)?.[0].toLowerCase();
  if (!suffix || !file.size || file.size > 2 * 1024 ** 3) {
    note.textContent = suffix ? "请选择不超过 2 GB 的非空视频" : "请选择 MP4、MOV、MKV、AVI、WebM 或 M4V 视频";
    note.setAttribute("data-error", "");
    return;
  }
  let checking = true;
  try {
    // A tab may outlive the local service. Refresh its token before sending bytes.
    for (let attempt = 0; attempt < 2; attempt++) {
      checking = true;
      note.textContent = attempt ? "正在重新连接本机服务…" : "正在连接本机服务…";
      const config = await fetch("/api/config", {signal, cache:"no-store"});
      const token = config.ok && (await config.json()).token;
      if (signal?.aborted) return;
      if (!token) throw Error("无法读取本机配置，请刷新页面");
      onToken?.(token);
      checking = false;
      note.textContent = file.name + " · 正在上传到本机…";
      const response = await fetch("/api/video/upload", {
        method:"POST", body:file, signal, cache:"no-store",
        headers:{"X-Control-Token":token, "Content-Type":"application/octet-stream", "X-Video-Suffix":suffix}
      });
      if (signal?.aborted) return;
      // Retry only an explicit rejection. An interrupted request may have been saved.
      if (response.status === 403 && !attempt) continue;
      const result = await response.json();
      if (!response.ok) throw Error(result.error || "本机服务未接受视频");
      if (!result.video_id) throw Error("未收到录像编号，请检查本机服务");
      return result.video_id;
    }
  } catch (error) {
    if (signal?.aborted) return;
    note.setAttribute("data-error", "");
    note.textContent = error instanceof TypeError
      ? checking ? "无法连接本机服务，请在服务恢复后重试。" : "上传连接中断，请重试。若文件已移动，请重新选择。"
      : "上传失败：" + error.message;
    retry.hidden = false;
  }
}
