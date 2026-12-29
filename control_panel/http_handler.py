"""HTTP and SSE request handler for the local control panel."""

from __future__ import annotations

import json
import mimetypes
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
from urllib.parse import unquote, urlsplit

from control_panel.settings import MAX_REQUEST_BYTES, MAX_VIDEO_BYTES, VIDEO_SUFFIXES
from control_panel.file_motion import FileMotionJobs
from control_panel.report_workbench import archive_view, report_mode, report_session, workbench_url
from manual_review_workflow import MAX_ANNOTATION_BYTES, llm_review_request_is_local

if TYPE_CHECKING:
    from local_control_panel import LocalPipelineController


_MAX_INJECTED_HTML_BYTES = 16 * 1024 * 1024


def _inject_workbench_back_link(html_text: str) -> str:
    """Inject a restrained return-to-workbench link when serving HTML reports over HTTP."""
    if "back-to-workbench" in html_text:
        return html_text
    if '<div class="header-tools">' in html_text:
        return html_text.replace(
            '<div class="header-tools">',
            '<div class="header-tools"><a class="refresh-button back-to-workbench" href="/" style="display:inline-flex;align-items:center;gap:4px;text-decoration:none;background:#142033;">← 返回工作台</a>',
            1,
        )
    if "</header>" in html_text:
        return html_text.replace(
            "</header>",
            '<a class="back-to-workbench" href="/" style="display:inline-flex;align-items:center;gap:4px;padding:6px 11px;border:1px solid var(--line,#d8d0c0);border-radius:8px;text-decoration:none;color:inherit;font-weight:600;white-space:nowrap;">← 返回工作台</a></header>',
            1,
        )
    return html_text


def _analysis_filters(query):
    days_raw = query.get("days", [None])[0]
    days_val = int(days_raw) if days_raw and str(days_raw).isdigit() else None
    dedup_raw = str(query.get("dedup", ["1"])[0] or "1").strip().lower()
    dedup_val = dedup_raw not in ("0", "false", "no", "off")
    return days_val, dedup_val


def _dashboard_status(status):
    result = {key: status.get(key) for key in (
        "state", "pid", "returncode", "elapsed_seconds", "racket_model", "resident_models", "logs",
    )}
    artifacts = status.get("artifacts") or {}
    result["artifacts"] = {key: artifacts.get(key) for key in ("session_id", "evidence_manifest_url")}
    if artifacts.get("live_3d_path"):
        result["artifacts"]["live_3d_enabled"] = True
    return result


def create_handler(controller: LocalPipelineController):
    # Each dashboard stream occupies an HTTP/1 connection for its entire lifetime.
    # Leave room in a six-connection browser pool for navigation and API calls.
    stream_slots = threading.BoundedSemaphore(4)
    motion_slot = threading.Lock()
    file_motion = FileMotionJobs(controller, motion_slot)

    class ControlPanelHandler(BaseHTTPRequestHandler):
        server_version = "TennisControlPanel/1.0"

        def log_message(self, format_string, *args):
            if getattr(self, "path", None) == "/api/live-3d" and len(args) > 1 and str(args[1]) == "200":
                return
            try:
                sys.stdout.write(
                    "[web] "
                    + (format_string % args)
                    + "\n"
                )
            except OSError:
                pass

        def do_HEAD(self):
            self._do_request(head_only=True)

        def do_GET(self):
            self._do_request(head_only=False)

        def _handle_sse(self):
            from urllib.parse import parse_qs
            dashboard = parse_qs(urlsplit(self.path).query).get("view") == ["dashboard"]
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def send_sse_event(event_name: str, data_dict: Any) -> None:
                if dashboard and event_name == "status":
                    data_dict = _dashboard_status(data_dict)
                payload = json.dumps(data_dict, ensure_ascii=False, separators=(",", ":"))
                msg = f"event: {event_name}\ndata: {payload}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()

            try:
                curr_status = controller.status()
                send_sse_event("status", curr_status)
                curr_swings = controller.session_events()
                send_sse_event("swings", curr_swings)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

            last_status_state = curr_status.get("state")
            last_resident_models = curr_status.get("resident_models")
            last_preparation = (curr_status.get("preparation_id"), curr_status.get("preparation"))
            last_pid = curr_status.get("pid")
            last_returncode = curr_status.get("returncode")
            last_logs = curr_status.get("logs") or []
            last_swings = curr_swings
            last_ping_time = time.time()
            last_status_time = time.time()

            while not controller.is_server_stopped():
                with controller._change_condition:
                    controller._change_condition.wait(timeout=0.3)

                if controller.is_server_stopped():
                    break

                now = time.time()
                try:
                    if now - last_ping_time >= 10.0:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        last_ping_time = now

                    curr_status = controller.status()
                    preparation = (curr_status.get("preparation_id"), curr_status.get("preparation"))
                    state_changed = (
                        curr_status.get("state") != last_status_state
                        or curr_status.get("resident_models") != last_resident_models
                        or preparation != last_preparation
                        or curr_status.get("pid") != last_pid
                        or curr_status.get("returncode") != last_returncode
                    )
                    curr_logs = curr_status.get("logs") or []
                    logs_changed = curr_logs != last_logs
                    elapsed_tick = (curr_status.get("state") == "running" and (now - last_status_time >= 1.0))

                    if state_changed or elapsed_tick or logs_changed:
                        send_sse_event("status", curr_status)
                        last_status_state = curr_status.get("state")
                        last_resident_models = curr_status.get("resident_models")
                        last_preparation = preparation
                        last_pid = curr_status.get("pid")
                        last_returncode = curr_status.get("returncode")
                        last_status_time = now

                    if logs_changed:
                        # Dashboard clients already receive the bounded log in status.
                        if not dashboard:
                            appended = curr_logs[:len(last_logs)] == last_logs
                            new_logs = curr_logs[len(last_logs):] if appended else curr_logs
                            send_sse_event("logs", {"logs": new_logs, "total": len(curr_logs)})
                        last_logs = curr_logs

                    curr_swings = controller.session_events()
                    # Cached reads share immutable event lists. Sidecar/clip updates
                    # replace them without changing the number of swings.
                    if curr_swings != last_swings:
                        send_sse_event("swings", curr_swings)
                        last_swings = curr_swings

                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    break
                except Exception:
                    break

        def _do_request(self, head_only: bool = False):
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/api/events", "/api/sse"):
                    if (self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none")
                            or self.headers.get("Origin") not in (None, "http://" + self.headers.get("Host", ""))):
                        self.send_error(HTTPStatus.FORBIDDEN)
                        return
                    if head_only:
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.end_headers()
                    elif not stream_slots.acquire(blocking=False):
                        # End EventSource retries. The dashboard falls back to polling.
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                    else:
                        try:
                            self._handle_sse()
                        finally:
                            stream_slots.release()
                elif path == "/":
                    self._send_file(controller.frontend_path, "text/html", head_only=head_only)
                elif path == "/astra":
                    self._send_file(controller.workspace / "astra.html", "text/html", no_cache=True, head_only=head_only)
                elif path in ("/api/astra/video", "/api/astra/timeline"):
                    if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
                        self.send_error(HTTPStatus.FORBIDDEN)
                        return
                    from urllib.parse import parse_qs, urlsplit
                    params = parse_qs(urlsplit(self.path).query)
                    sid = params.get("session_id", [""])[0]
                    media = params.get("media", ["source"])[0]
                    event_id = params.get("event_id", [None])[0]
                    if media == "clip" and path.endswith("/timeline"):
                        raise ValueError("直播片段没有逐帧时间轴")
                    if event_id is not None and not event_id.isdecimal():
                        raise ValueError("无效动作编号")
                    video, times = controller.review_center.source(
                        sid, media=media, event_id=int(event_id) if event_id is not None else None)
                    if path.endswith("/video"):
                        self._send_file(video, no_cache=True, head_only=head_only)
                    else:
                        self._send_json(times, head_only=head_only)
                elif path == "/ground-calibration":
                    self._send_file(controller.workspace / 'ground_calibration.html', 'text/html', head_only=head_only)
                elif path == '/api/ground/lane2-reference':
                    self._send_file(controller.workspace / 'validation/lane2_ground_reference_20261005.json', 'application/json', head_only=head_only)
                elif path in ("/mirror-calibration", "/mirror_calibration.html"):
                    calib_html = controller.workspace / "mirror_calibration.html"
                    if calib_html.exists():
                        self._send_file(calib_html, "text/html", head_only=head_only)
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND, "mirror_calibration.html not found")
                elif path in ("/player-compare", "/player_compare.html"):
                    compare_html = controller.workspace / "player_compare.html"
                    if compare_html.exists():
                        self._send_file(compare_html, "text/html", head_only=head_only)
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND, "player_compare.html not found")
                elif path in ("/api/mirror/info", "/api/info"):
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    self._send_json(controller.mirror_info(query.get("context_id", [""])[0]), head_only=head_only)
                elif path == "/api/mirror/depth-geometry":
                    from urllib.parse import parse_qs, urlsplit
                    from mirror_depth_visualization import compute_mirror_depth_geometry
                    query = parse_qs(urlsplit(self.path).query)
                    p_y = float(query.get("player_y", ["4.68"])[0])
                    w_y = float(query.get("wall_y", ["6.20"])[0])
                    options = {}
                    if query.get("context_id"):
                        camera = controller.mirror_info(query["context_id"][0])["optics_camera"]
                        options.update(cam_h=camera["cam_h"], cam_pitch_deg=camera["cam_pitch_deg"])
                        if camera.get("wall_y") is not None and "wall_y" not in query:
                            w_y = camera["wall_y"]
                    if "cam_h" in query:
                        options["cam_h"] = float(query["cam_h"][0])
                    if "pitch" in query:
                        options["cam_pitch_deg"] = float(query["pitch"][0])
                    geom = compute_mirror_depth_geometry(player_y=p_y, wall_y=w_y, **options)
                    self._send_json(geom, head_only=head_only)
                elif path in ("/api/mirror/frame", "/api/frame"):
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    f_idx = int(query.get("index", ["0"])[0])
                    image = controller.mirror_frame(f_idx, query.get("context_id", [""])[0])
                    self._send_bytes(image, "image/jpeg", no_cache=True, head_only=head_only)
                elif path == "/api/config":
                    self._send_json(controller.public_config(), head_only=head_only)
                elif path == "/api/roi/config":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    s_id = query.get("stream_id", [None])[0]
                    self._send_json(controller.roi_info(stream_id=s_id), head_only=head_only)
                elif path == "/api/status":
                    from urllib.parse import parse_qs, urlsplit
                    status = controller.status()
                    if parse_qs(urlsplit(self.path).query).get("view") == ["dashboard"]:
                        status = _dashboard_status(status)
                    self._send_json(status, head_only=head_only)
                elif path == "/api/sessions":
                    self._send_json(controller.list_sessions(), head_only=head_only)
                elif path == "/api/sessions/duplicates":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    p_id = query.get("player_id", [None])[0]
                    self._send_json(controller.list_duplicate_sessions(player_id=p_id), head_only=head_only)
                elif path == "/api/players":
                    self._send_json({"players": controller.list_players()}, head_only=head_only)
                elif path == "/api/players/avatar":
                    from urllib.parse import parse_qs, urlsplit
                    if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
                        self.send_error(HTTPStatus.FORBIDDEN)
                        return
                    query = parse_qs(urlsplit(self.path).query)
                    image = controller.training_history.avatar_bytes(
                        query.get("player_id", [""])[0], query.get("v", [""])[0])
                    if not image:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    self._send_bytes(image, "image/jpeg", no_cache=True, head_only=head_only)
                elif path == "/api/players/growth":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    self._send_json(controller.player_growth(query.get("player_id", [""])[0],
                                                             query.get("session_id", [None])[0]),
                                    head_only=head_only)
                elif path == "/api/players/compare":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    p_id = query.get("player_id", [None])[0]
                    s_type = query.get("stroke_type", [None])[0]
                    days_val, dedup_val = _analysis_filters(query)
                    self._send_json(
                        controller.compare_player_sessions(player_id=p_id, stroke_type=s_type,
                                                           days=days_val, dedup=dedup_val),
                        head_only=head_only,
                    )
                elif path == "/api/players/global-profile":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    p_id = query.get("player_id", [None])[0]
                    days_val, dedup_val = _analysis_filters(query)
                    self._send_json(
                        controller.get_player_global_profile(
                            player_id=p_id,
                            days=days_val,
                            dedup=dedup_val,
                        ),
                        head_only=head_only,
                    )
                elif path in ("/api/players/training-history", "/api/players/training-history/events"):
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    if path.endswith("/events"):
                        result = controller.training_history.events(
                            query.get("session_id", [""])[0],
                            query.get("stroke_type", ["all"])[0],
                        )
                    else:
                        result = controller.training_history.overview(
                            query.get("player_id", [None])[0],
                            scope=query.get("scope", ["player"])[0],
                            offset=int(query.get("offset", ["0"])[0]),
                            limit=int(query.get("limit", ["25"])[0]),
                        )
                    self._send_json(result, head_only=head_only)
                elif path == "/api/players/coach-reviews":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    p_id = query.get("player_id", ["default"])[0]
                    side = query.get("stroke_side", [None])[0]
                    limit_raw = query.get("limit", ["20"])[0]
                    limit = int(limit_raw) if str(limit_raw).isdigit() else 20
                    self._send_json(
                        controller.list_coach_reviews(
                            player_id=p_id,
                            stroke_side=side,
                            limit=limit,
                        ),
                        head_only=head_only,
                    )
                elif path == "/api/players/trajectory-summary":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    p_id = query.get("player_id", [None])[0]
                    side = query.get("stroke_side", ["forehand"])[0]
                    days_val, dedup_val = _analysis_filters(query)
                    self._send_json(
                        controller.get_player_trajectory_summary(
                            player_id=p_id,
                            stroke_side=side,
                            days=days_val,
                            dedup=dedup_val,
                        ),
                        head_only=head_only,
                    )
                elif path == "/api/session/swing-trajectory":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    s_id = query.get("session_id", [""])[0]
                    ev_raw = query.get("event_id", [""])[0]
                    if not s_id or not str(ev_raw).lstrip("-").isdigit():
                        self._send_json({"error": "缺少合法的 session_id 或 event_id"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json(
                        controller.get_swing_trajectory(session_id=s_id, event_id=int(ev_raw)),
                        head_only=head_only,
                    )
                elif path == "/api/session/events":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    s_id = query.get("session_id", [None])[0]
                    feed = controller.session_events(session_id=s_id)
                    version = feed.get("feed_version")
                    etag = f'"{version}"' if version else None
                    if etag and self.headers.get("If-None-Match") == etag:
                        self.send_response(HTTPStatus.NOT_MODIFIED)
                        self.send_header("ETag", etag)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                    else:
                        self._send_json(feed, head_only=head_only, etag=etag)
                elif path == "/api/session/summary":
                    from urllib.parse import parse_qs, urlsplit
                    query = parse_qs(urlsplit(self.path).query)
                    s_id = query.get("session_id", [None])[0]
                    self._send_json(controller.session_summary(session_id=s_id), head_only=head_only)
                elif path == "/api/manual-review/state":
                    self._send_json(
                        controller.manual_review_state(
                            self.headers.get("X-Manual-Review-Report")
                        ),
                        head_only=head_only,
                    )
                elif path == "/api/live-3d":
                    after = self.headers.get("X-Live-3D-After")
                    self._send_json(controller.live_3d_snapshot(after), head_only=head_only)
                elif path == "/api/live-preview":
                    preview = controller.live_preview_path()
                    if preview is None or not preview.exists():
                        self.send_error(
                            HTTPStatus.NOT_FOUND,
                            "Live preview not ready",
                        )
                    else:
                        self._send_file(preview, "image/jpeg", no_cache=True, head_only=head_only)
                elif path.startswith("/static/"):
                    relative_str = path[len("/static/") :].lstrip("/")
                    static_root = controller.workspace / "static"
                    try:
                        resolved_file = (static_root / relative_str).resolve()
                        if not resolved_file.is_relative_to(static_root.resolve()):
                            self.send_error(HTTPStatus.FORBIDDEN)
                        elif not resolved_file.is_file():
                            self.send_error(HTTPStatus.NOT_FOUND)
                        else:
                            self._send_file(resolved_file, head_only=head_only)
                    except Exception:
                        self.send_error(HTTPStatus.NOT_FOUND)
                elif path.startswith("/artifacts/"):
                    artifact = controller.artifact_path(
                        path[len("/artifacts/") :]
                    )
                    mode = report_mode(self.path)
                    report_sid = report_session(controller, artifact, mode) if artifact.suffix.lower() == ".html" else None
                    if report_sid and mode not in ("snapshot", "editor"):
                        self.send_response(HTTPStatus.FOUND)
                        self.send_header("Location", workbench_url(report_sid))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                    if (
                        artifact.is_file()
                        and artifact.suffix.lower() == ".html"
                        and (report_sid or artifact.stat().st_size <= _MAX_INJECTED_HTML_BYTES)
                    ):
                        try:
                            raw_html = artifact.read_text(encoding="utf-8")
                        except UnicodeDecodeError:
                            self._send_file(artifact, head_only=head_only)
                        else:
                            rendered = (archive_view(raw_html, report_sid, mode) if report_sid
                                        else _inject_workbench_back_link(raw_html))
                            self._send_bytes(
                                rendered.encode("utf-8"),
                                "text/html; charset=utf-8",
                                no_cache=True,
                                head_only=head_only,
                            )
                    else:
                        self._send_file(artifact, head_only=head_only)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Seeking cancels the previous browser range request. Its response is already closed.
                self.close_connection = True
            except (ValueError, RuntimeError, OSError) as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.BAD_REQUEST,
                    head_only=head_only,
                )

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            allowed_paths = {
                "/api/motion-3d",
                "/api/motion-3d/file",
                "/api/mirror/open", "/api/save_config", "/api/mirror/save_config",
                "/api/preview_backview", "/api/mirror/preview_backview",
                "/api/astra",
                "/api/preview",
                "/api/video/context",
                "/api/video/reference",
                "/api/video/face-suggestion",
                "/api/start",
                "/api/prepare",
                "/api/video/upload",
                "/api/stop",
                "/api/manual-review/evaluate",
                "/api/manual-review/auto-calibrate",
                "/api/roi/config",
                "/api/ground/preview",
                "/api/ground/info",
                "/api/ground/check",
                "/api/ground/save",
                "/api/ground/profile/import",
                "/api/players",
                "/api/players/global-review",
                "/api/players/training-history/reindex",
                "/api/players/training-history/assign",
                "/api/players/training-history/avatar",
                "/api/players/training-history/delete",
                "/api/players/training-history/restore",
                "/api/players/training-history/restore-archive",
                "/api/players/training-history/purge",
                "/api/players/training-history/purge-preview",
                "/api/players/training-history/purge-session",
                "/api/sessions/assign-player",
                "/api/sessions/assign-player-batch",
                "/api/sessions/dedup-cleanup",
            }
            if path not in allowed_paths:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if self.headers.get("X-Control-Token") != controller.token:
                self._send_json(
                    {"error": "控制令牌无效，请刷新页面"},
                    status=HTTPStatus.FORBIDDEN,
                )
                return
            try:
                if path == "/api/video/upload":
                    self.connection.settimeout(120)
                    self._send_json(controller.upload_video(
                        self.rfile, int(self.headers.get("Content-Length", "0")),
                        self.headers.get("X-Video-Suffix", ""),
                    ))
                    return
                payload = self._read_json(
                    max_bytes=(
                        MAX_ANNOTATION_BYTES
                        if path in ("/api/manual-review/evaluate", "/api/manual-review/auto-calibrate")
                        else MAX_REQUEST_BYTES
                    )
                )
                remote_coach = path in ("/api/start", "/api/prepare") and (
                    payload.get("astra_review") is True or payload.get("llm_coach", "off") != "off"
                    or payload.get("deepseek_coach"))
                if (path in ("/api/astra", "/api/video/face-suggestion", "/api/video/reference") or remote_coach) and not llm_review_request_is_local(self.headers):
                    self._send_json({"error": "llm_requires_local_json_request"}, status=HTTPStatus.FORBIDDEN)
                    return
                if path in ("/api/motion-3d", "/api/motion-3d/file"):
                    if not llm_review_request_is_local(self.headers):
                        self._send_json({"error": "三维复盘仅支持本机访问"}, status=HTTPStatus.FORBIDDEN)
                        return
                    if path == "/api/motion-3d/file":
                        result = file_motion.request(payload)
                        if isinstance(result, bytes):
                            self._send_bytes(result, "application/json; charset=utf-8", no_cache=True)
                        else:
                            self._send_json(result)
                        return
                    if not motion_slot.acquire(blocking=False):
                        self._send_json({"error": "另一场三维复盘正在生成，请稍后重试"}, status=HTTPStatus.CONFLICT)
                        return
                    try:
                        data = controller.review_center.motion_replay(payload)
                    finally:
                        motion_slot.release()
                    self._send_bytes(data, "application/json; charset=utf-8", no_cache=True)
                elif path == "/api/mirror/open":
                    self._send_json(controller.mirror_open(payload))
                elif path in ("/api/save_config", "/api/mirror/save_config"):
                    self._send_json(controller.mirror_save_config(payload))
                elif path in ("/api/preview_backview", "/api/mirror/preview_backview"):
                    self._send_bytes(controller.mirror_preview_backview(payload), "image/jpeg", no_cache=True)
                elif path == "/api/astra":
                    self._send_json(controller.review_center.request(payload))
                elif path in ("/api/video/context", "/api/video/face-suggestion"):
                    self._send_json(controller.video_context(payload, face=path.endswith("/face-suggestion")))
                elif path == "/api/video/reference":
                    self._send_bytes(controller.video_reference(payload), "image/jpeg", no_cache=True)
                elif path == "/api/preview":
                    image, source_size = controller.preview_with_size(payload)
                    self._send_bytes(image, "image/jpeg", no_cache=True, source_size=source_size)
                elif path == "/api/start":
                    self._send_json(controller.start(payload))
                elif path == "/api/prepare":
                    self._send_json(controller.prepare(payload))
                elif path == "/api/stop":
                    self._send_json(controller.stop())
                elif path == "/api/roi/config":
                    self._send_json(controller.save_roi_boundary(payload))
                elif path == '/api/ground/preview':
                    self._send_json(controller.ground_preview(payload))
                elif path == '/api/ground/info':
                    self._send_json(controller.ground_info(payload))
                elif path == '/api/ground/check':
                    self._send_json(controller.save_ground_calibration(payload, check_only=True))
                elif path == '/api/ground/save':
                    self._send_json(controller.save_ground_calibration(payload))
                elif path == '/api/ground/profile/import':
                    self._send_json(controller.import_ground_camera_profile(payload))
                elif path == "/api/players":
                    self._send_json(controller.create_or_update_player(payload))
                elif path == "/api/players/global-review":
                    self._send_json(controller.generate_player_global_review(payload))
                elif path == "/api/players/training-history/reindex":
                    self._send_json(controller.reindex_training_history())
                elif path == "/api/players/training-history/assign":
                    self._send_json(controller.training_history.assign(payload))
                elif path == "/api/players/training-history/avatar":
                    self._send_json(controller.training_history.set_avatar(payload))
                elif path == "/api/players/training-history/purge":
                    self._send_json(controller.purge_missing_training_history(payload))
                elif path in ("/api/players/training-history/purge-preview",
                              "/api/players/training-history/purge-session"):
                    from control_panel.session_purge import purge_session
                    self._send_json(purge_session(controller, payload, preview=path.endswith("/purge-preview")))
                elif path in (
                    "/api/players/training-history/delete",
                    "/api/players/training-history/restore",
                    "/api/players/training-history/restore-archive",
                ):
                    session_id = payload.get("session_id")
                    if not isinstance(session_id, str) or not session_id:
                        raise ValueError("请指定训练记录 ID")
                    if path.endswith("/delete"):
                        self._send_json(controller.delete_training_history_record(session_id, payload.get("snapshot_version")))
                    elif path.endswith("/restore-archive"):
                        self._send_json(controller.restore_archived_training(session_id))
                    else:
                        self._send_json(controller.training_history.restore(session_id))
                elif path == "/api/sessions/assign-player":
                    self._send_json(controller.assign_session_player(payload))
                elif path == "/api/sessions/assign-player-batch":
                    self._send_json(controller.assign_sessions_player_batch(payload))
                elif path == "/api/sessions/dedup-cleanup":
                    self._send_json(controller.cleanup_duplicate_sessions(payload))
                elif path == "/api/manual-review/evaluate":
                    if self.headers.get("X-Manual-Review-Version") is not None:
                        payload["_expected_edit_version"] = self.headers["X-Manual-Review-Version"]
                    self._send_json(
                        controller.evaluate_manual_review(
                            payload,
                            self.headers.get("X-Manual-Review-Report"),
                        )
                    )
                elif path == "/api/manual-review/auto-calibrate":
                    if payload.get("use_llm") is True and not llm_review_request_is_local(self.headers):
                        self._send_json({"error": "llm_requires_local_json_request"}, status=HTTPStatus.FORBIDDEN)
                        return
                    self._send_json(
                        controller.auto_calibrate_manual_review(
                            payload,
                            self.headers.get("X-Manual-Review-Report"),
                        )
                    )
            except FileNotFoundError as exc:
                self._send_json(
                    {
                        "error": "manual_review_unavailable",
                        "message": str(exc),
                    },
                    status=HTTPStatus.NOT_FOUND,
                )
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(
                    {
                        "error": (
                            "invalid_annotations"
                            if path in ("/api/manual-review/evaluate", "/api/manual-review/auto-calibrate")
                            else str(exc)
                        ),
                        "message": str(exc),
                    },
                    status=(
                        HTTPStatus.UNPROCESSABLE_ENTITY
                        if path in ("/api/manual-review/evaluate", "/api/manual-review/auto-calibrate")
                        else HTTPStatus.BAD_REQUEST
                    ),
                )
            except (RuntimeError, OSError) as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=HTTPStatus.BAD_REQUEST,
                )
            except Exception as exc:
                if path not in ("/api/manual-review/evaluate", "/api/manual-review/auto-calibrate"):
                    raise
                self._send_json(
                    {"error": "workflow_failed", "message": str(exc)},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )

        def _read_json(self, max_bytes: int = MAX_REQUEST_BYTES) -> Dict[str, Any]:
            if "application/json" not in self.headers.get(
                "Content-Type",
                "",
            ):
                raise ValueError("请求必须使用 application/json")
            length = int(self.headers.get("Content-Length") or 0)
            if length < 0 or length > max_bytes:
                raise ValueError("请求内容过大")
            raw = self.rfile.read(length)
            value = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(value, dict):
                raise ValueError("请求 JSON 必须是对象")
            return value

        def _send_json(
            self,
            payload: Dict[str, Any],
            status: HTTPStatus = HTTPStatus.OK,
            head_only: bool = False,
            etag: Optional[str] = None,
        ):
            self._send_bytes(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8"),
                "application/json; charset=utf-8",
                status=status,
                no_cache=True,
                head_only=head_only,
                etag=etag,
            )

        def _send_file(
            self,
            path: Path,
            content_type: Optional[str] = None,
            no_cache: bool = False,
            head_only: bool = False,
        ):
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            resolved_type = (
                content_type
                or mimetypes.guess_type(str(path))[0]
                or "application/octet-stream"
            )
            if resolved_type in ("text/css", "text/javascript", "text/html"):
                resolved_type = f"{resolved_type}; charset=utf-8"
            file_size = path.stat().st_size
            start, end = 0, file_size - 1
            requested = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if requested:
                first, last = requested.groups()
                if first:
                    start = int(first)
                    if last:
                        end = min(end, int(last))
                else:
                    start = max(0, file_size - int(last or 0))
                if start > end:
                    self.send_response(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
            length = end - start + 1
            self.send_response(int(HTTPStatus.PARTIAL_CONTENT if requested else HTTPStatus.OK))
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Type", resolved_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            if no_cache:
                self.send_header(
                    "Cache-Control",
                    "no-store, no-cache, must-revalidate",
                )
            self.end_headers()
            if not head_only:
                with path.open("rb") as f:
                    f.seek(start)
                    # Browsers often ask for the entire remaining movie, then seek again.
                    while length:
                        chunk = f.read(min(length, 256 * 1024))
                        if not chunk:
                            self.close_connection = True
                            break
                        self.wfile.write(chunk)
                        length -= len(chunk)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: HTTPStatus = HTTPStatus.OK,
            no_cache: bool = False,
            head_only: bool = False,
            source_size=None,
            etag: Optional[str] = None,
        ):
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            if etag:
                self.send_header("ETag", etag)
            if source_size:
                self.send_header("X-Source-Size", "%dx%d" % source_size)
            if no_cache:
                self.send_header(
                    "Cache-Control",
                    "no-store, no-cache, must-revalidate",
                )
            self.end_headers()
            if not head_only:
                self.wfile.write(data)

    return ControlPanelHandler

