"""One admission rule for raw, published and reanalysed training recordings."""
import json
from functools import lru_cache


@lru_cache(maxsize=1024)
def _read_status(path, identity):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return "invalid"
    status = manifest.get("status")
    if status in (None, "completed", "stopped"):
        return "eligible"
    return "failed" if status == "failed" else "pending"


def training_status(directory):
    """The current manifest takes priority over metadata frozen in an old revision."""
    try:
        files = list(directory.glob("*_evidence_manifest.json"))
        if (directory/"evidence_manifest.json").is_file():
            files.append(directory/"evidence_manifest.json")
        if not files:
            return "eligible"  # Legacy sessions predate evidence manifests.
        if len(files) != 1:
            return "invalid"
        st = files[0].stat()
        return _read_status(files[0], (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    except (ValueError, OSError):
        return "invalid"


def eligible_for_training(row):
    """Legacy rows predate both the manifest state and the local index status."""
    return row.get("training_status", "eligible") == "eligible" and row.get("index_status", "ready") == "ready"


def canonical_rank(row):
    """Prefer reviewed runs, then dual view and coverage. OSD never breaks a tie."""
    reviewed = {"manual": 2, "ai": 1}.get(row.get("event_revision_source"), 0)
    dual = bool(row.get("is_dual_view") or row.get("view_mode") == "dual_view")
    count = int(row.get("event_count") or 0)
    timestamp = row.get("analysis_timestamp") or row.get("timestamp") or 0
    return reviewed, dual, count, timestamp, row["session_id"]
