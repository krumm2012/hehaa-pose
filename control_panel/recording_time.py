"""Local camera wall time. Never substitute this clock for source PTS or analysis history."""
from contextlib import closing
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

COURT_TZ = timezone(timedelta(hours=8))
VERSION = "court-osd-v1"
# The court cameras draw 8x10 bitmap cells in a 2560x1440 canvas, switching
# black/white per glyph. Columns skip 年, 月, 日 and the weekday (not a timestamp).
_COLUMNS = (0, 1, 2, 3, 6, 7, 10, 11, 22, 23, 24, 25, 26, 27, 28, 29)
_DIGITS = np.unpackbits(np.frombuffer(bytes.fromhex("""
    386cc6c6d6d6c6c66c38 1838781818181818187e 7cc6060c183060c0c6fe
    7cc606063c060606c67c 0c1c3c6cccfe0c0c0c1e fec0c0c0fc060606c67c
    3860c0c0fcc6c6c6c67c fec606060c1830303030 7cc6c6c67cc6c6c6c67c
    7cc6c6c67e0606060c78 00001818000000181800
"""), dtype=np.uint8)).reshape(11, 80).astype(bool)


def read_osd(frame):
    """Read the complete date and time or abstain on unsupported layouts."""
    h, w = frame.shape[:2]
    if w < 960 or abs(w/h - 16/9) > .02:
        return None
    crop = frame[round(h*88/1440):round(h*128/1440), :round(w*960/2560)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    cells = cv2.resize(gray, (240, 10), interpolation=cv2.INTER_AREA)
    values = cells.reshape(10, 30, 8).transpose(1, 0, 2)[list(_COLUMNS)].reshape(-1, 80)
    # Bright and dark backgrounds (nets and mirrors) can have the same colour
    # as ink. Penalise missing strokes more than isolated background pixels.
    ink = np.stack([values < 48, values > 208], axis=1)[:, :, None, :]
    missing = (~ink & _DIGITS).sum(-1)
    extra = (ink & ~_DIGITS).sum(-1)
    costs = (3*missing + extra).min(axis=1)
    best = costs.argmin(axis=1)
    if np.any(costs.min(axis=1) > 26) or list(np.flatnonzero(best == 10)) != [10, 13]:
        return None
    text = ''.join('0123456789:'[n] for n in best)
    try:
        dt = datetime.strptime(text, '%Y%m%d%H:%M:%S')
    except ValueError:
        return None
    return dt.replace(tzinfo=COURT_TZ) if 2000 <= dt.year < 2100 else None


class RecordingClock:
    """Check several overlay ticks during the first three seconds."""

    def __init__(self):
        self.samples = []
        self.start = None
        self.next_at = 0.
        self.done = False

    def observe(self, elapsed, frame):
        if self.done or elapsed is None or not np.isfinite(elapsed):
            return
        if self.start is None:
            self.start = elapsed
        offset = elapsed - self.start
        if offset < self.next_at:
            return
        self.done = offset >= 3.2
        if offset > 3.6:
            return
        self.next_at = offset + .18
        try:
            stamp = read_osd(frame)
        except (ValueError, cv2.error, IndexError):
            return
        if stamp:
            self.samples.append((round(offset * 1000), int(stamp.timestamp())))

    def result(self):
        # Each truncated OSD second implies a 1000 ms interval for frame zero.
        # Use the largest overlap to reject torn digits during second changes.
        if len(self.samples) < 5:
            return None
        origins = [stamp * 1000 - offset for offset, stamp in self.samples]
        candidates = []
        for start in origins:
            valid = [(t, s) for t, s in self.samples if (start+t)//1000 == s]
            if len({s for _, s in valid}) >= 2 and valid[-1][0] - valid[0][0] >= 1000:
                end = min(s*1000-t+999 for t, s in valid)
                candidates.append((len(valid), start//1000, end//1000))
        if not candidates:
            return None
        votes = max(c[0] for c in candidates)
        if votes < max(5, len(origins)*.75):
            return None
        plausible = {sec for n, a, b in candidates if n == votes for sec in (a, b)}
        offset, first = self.samples[0]
        if offset == 0:
            return (first, 'osd', votes) if first in plausible else None
        if offset <= 1000 and len(plausible) == 1:
            return plausible.pop(), 'osd_inferred', votes
        return None


def probe_file(path):
    clock = RecordingClock()
    cap = cv2.VideoCapture(str(path))
    try:
        for _ in range(360):
            if clock.done or not cap.grab():
                break
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if clock.start is not None and pts - clock.start < clock.next_at:
                continue
            ok, image = cap.retrieve()
            if not ok:
                break
            clock.observe(pts, image)
    finally:
        cap.release()
    return clock.result()


def clock_key(row):
    return row.get("source_sha256") or "session:" + row["session_id"]


def training_time(row):
    return row.get("recorded_at") or row["timestamp"]


def apply_clocks(conn, rows, *, project=False):
    """Preserve the run clock on raw rows. Project only on copies for history charts."""
    clocks = {row[0]: row[1:] for row in conn.execute(
        "SELECT media_key, recorded_at, basis FROM recording_times WHERE version=?", (VERSION,))}
    for row in rows:
        timestamp, basis = clocks.get(clock_key(row), (None, "analysis"))
        row.update(recorded_at=timestamp, time_basis=basis)
        if project and training_time(row):
            row["analysis_timestamp"] = row["timestamp"]
            row["timestamp"] = training_time(row)
            row["display_time"] = datetime.fromtimestamp(row["timestamp"], COURT_TZ).strftime("%Y-%m-%d %H:%M:%S")


def index_clock(db, key, *, path=None, capture=None):
    """Decode a given local original once. Cache negative reads, never a missing file."""
    with db._lock, closing(db._connect()) as conn:
        old = conn.execute("SELECT recorded_at FROM recording_times WHERE media_key=? AND version=?",
                           (key, VERSION)).fetchone()
    if old and (old[0] or not capture):
        return
    result = None
    if isinstance(capture, dict) and capture.get("version") == VERSION:
        stamp, votes = capture.get("recorded_at"), capture.get("samples")
        if (type(stamp) is int and 946656000 <= stamp < 4102416000 and type(votes) is int
                and 5 <= votes <= 24 and capture.get("basis") in ("osd", "osd_inferred")):
            result = (stamp, capture["basis"], votes)
    if not result:
        if not path:
            return
        try:
            result = probe_file(path)
        except (cv2.error, OSError, ValueError):
            return
    stamp, basis, votes = result or (None, "analysis", 0)
    with db._lock, closing(db._connect()) as conn, conn:
        conn.execute("""
            INSERT INTO recording_times(media_key, version, recorded_at, basis, samples) VALUES(?,?,?,?,?)
            ON CONFLICT(media_key) DO UPDATE SET version=excluded.version, recorded_at=excluded.recorded_at,
              basis=excluded.basis, samples=excluded.samples
            WHERE recording_times.version != excluded.version OR recording_times.recorded_at IS NULL
        """, (key, VERSION, stamp, basis, votes))
