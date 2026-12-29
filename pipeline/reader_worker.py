"""Reader process: decode frames, lease shared-memory slots, drive the source clock.

Moved verbatim from main_pipe.py:MultiprocessPipeline; bound back as methods."""

from __future__ import annotations

from multiprocessing import shared_memory
from control_panel.recording_time import RecordingClock
from reader_runtime import DeadlinePacer, SourceFrameClock, SourceMediaClock
import cv2
import numpy as np
import queue
import time


def run_reader_process(self, ignore_child_interrupts_fn=None, deadline_pacer_cls=None):
    """进程 1: 稳定解码流"""
    (ignore_child_interrupts_fn() if ignore_child_interrupts_fn else None)
    print("🚀 [Reader] 等待 AI 载入...")
    while not self.inf_ready.wait(timeout=0.5):
        if self.stop_event.is_set():
            self.rd_done.set()
            return
    if self.stop_event.is_set():
        self.rd_done.set()
        return

    if getattr(self, 'lossless_realtime', False):
        while not self.analyzer_ready.wait(timeout=.25):
            if self.stop_event.is_set():self.rd_done.set();return
    cap = self._open_capture()
    shms = [shared_memory.SharedMemory(name=name) for name in self.shm_names]
    shared_frames = [
        np.ndarray((self.height, self.width, 3), dtype=np.uint8, buffer=s.buf)
        for s in shms
    ]

    perf_cfg = self.config.get('pipeline_perf', {})
    if self.live_mode:
        limit_reader_fps = bool(perf_cfg.get('live_limit_reader_fps', True))
    else:
        limit_reader_fps = bool(perf_cfg.get('limit_reader_fps', True))
    max_lag_intervals = (
        float(perf_cfg.get('live_reader_max_lag_frames', 1.0))
        if self.live_mode and not getattr(self, 'lossless_realtime', False)
        else None
    )
    pacer = (deadline_pacer_cls or DeadlinePacer)(
        self.fps if limit_reader_fps else 0.0,
        max_lag_intervals=max_lag_intervals,
    )
    frame_clock = SourceFrameClock()
    stream_nominal_fps = bool(
        self.is_stream_source
        and (self.config.get('pipeline_perf') or {}).get('stream_nominal_fps_enabled', True)
    )
    clock = RecordingClock() if getattr(self, 'recording_clock', None) is not None else None
    media_clock = SourceMediaClock(
        self.fps,
        "stream" if self.is_stream_source else "video_file",
        allow_stream_nominal_fps=stream_nominal_fps,
    )
    if self.live_mode:
        print(
            f"⚡ [Reader] 直播缓冲槽: {self.shm_num} | "
            f"推理邮箱: {1 if self.drop_stale_frames else self.shm_num} | "
            f"时间线节流: {'开启' if limit_reader_fps else '关闭'} | "
            f"{'允许丢旧帧' if self.drop_stale_frames else '连续处理，满槽等待'}"
        )
    elif limit_reader_fps:
        print(f"⏱️ [Reader] 绝对时间线节流: {self.fps:.2f} FPS")
    else:
        print(f"🚀 [Reader] 离线全速模式 | 共享缓冲槽: {self.shm_num} | 时间线节流: 关闭")

    source_schedule_start = time.perf_counter()
    try:
        while not self.stop_event.is_set():
            if self.max_frames and frame_clock.processed_count >= self.max_frames:
                print(f"✅ [Reader] 达到最大帧数 {self.max_frames}，结束实时输入")
                break

            slot = None
            if self.drop_stale_frames:
                try:
                    stale_task = self.q_inference.get_nowait()
                    slot = stale_task['slot']
                    with self.dropped_stale_frames.get_lock():
                        self.dropped_stale_frames.value += 1
                except queue.Empty:
                    pass

            if slot is None:
                try:
                    timeout = self.live_slot_wait if self.drop_stale_frames else 2.0
                    slot = self.q_free.get(timeout=timeout)
                except queue.Empty:
                    if self.drop_stale_frames:
                        if cap.grab():
                            frame_clock.dropped()
                            with self.dropped_stale_frames.get_lock():
                                self.dropped_stale_frames.value += 1
                            # Discarded frames still consume source time. Without
                            # pacing, one transient stall fast-forwards local video.
                            delay = pacer.next_delay()
                            if delay > 0 and self.stop_event.wait(delay):
                                break
                        elif not self.is_stream_source:
                            break
                        continue
                    print("⚠️ [Reader] 延迟积压，等待消费...")
                    continue
                except Exception as exc:
                    print(f"❌ [Reader] 获取空闲缓冲失败: {exc}")
                    self.stop_event.set()
                    raise RuntimeError("Reader buffer acquisition failed") from exc

            ret, frame = cap.read(shared_frames[slot])
            captured_at = time.perf_counter()
            captured_at_unix_ns = time.time_ns()
            if not ret:
                self.q_free.put(slot)
                if self.is_stream_source and self.live_reconnect and not self.stop_event.is_set():
                    print("⚠️ [Reader] 码流中断，准备重连...")
                    cap.release()
                    if self.stop_event.wait(self.live_reconnect_delay):
                        break
                    cap = self._open_capture()
                    if not cap.isOpened():
                        print("⚠️ [Reader] 重连失败，继续重试")
                    continue
                break

            source_frame_id = frame_clock.accepted()
            source_time = media_clock.observe(
                source_frame_id,
                cap.get(cv2.CAP_PROP_POS_MSEC) if not self.is_stream_source else None,
            )
            if clock is not None and not clock.done:
                clock.observe(captured_at if self.is_stream_source else source_time['timestamp_seconds'], frame)
            if frame is not shared_frames[slot]:
                shared_frames[slot][:] = frame[:]
            import struct
            struct.pack_into('<q', shms[slot].buf, self.frame_size, source_frame_id)
            self.q_inference.put({
                'idx': source_frame_id,
                'slot': slot,
                'captured_at': captured_at,
                'captured_at_unix_ns': captured_at_unix_ns,
                'reader_schedule_lag_ms': max(0., (captured_at-source_schedule_start-source_frame_id/self.fps)*1000) if self.fps else None,
                'source_time': source_time,
            })

            delay = pacer.next_delay()
            if delay > 0 and self.stop_event.wait(delay):
                break
    finally:
        result = clock.result() if clock else None
        if result:
            self.recording_clock[:] = (result[0], int(result[1] == 'osd_inferred'), result[2])
        cap.release()
        for s in shms:
            s.close()
        self.rd_done.set()

    print(
        f"✅ [Reader] 结束，共解析 {frame_clock.processed_count} 帧"
        f" | 源时间线 {frame_clock.source_count} 帧"
    )
