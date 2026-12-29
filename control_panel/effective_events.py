"""Resolve published swing revisions while retaining the raw analysis artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from analysis_metric_delivery import normalize_swing_event_for_delivery


_REVISION_ID = re.compile(r"[0-9a-f]{32}")
_MANUAL_STATE_SUFFIX = "_manual_review_state.json"
AI_MARKER = "astra_current.json"


def _read_document(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(document):
    encoded = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _signature(path):
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size
    except OSError:
        return None


def _manual_marker(event_path):
    stem = event_path.stem.removesuffix("_events")
    return event_path.with_name(f"{stem}{_MANUAL_STATE_SUFFIX}")


@lru_cache(maxsize=64)
def _publication(marker, signature):
    try:
        return _read_document(marker)
    except (OSError, ValueError):
        return {}


def _source_frames(event_path):
    for name in ("final_frames.jsonl", "frames.jsonl"):
        path = event_path.with_name(name)
        if path.is_file():
            return path
    return next(iter(sorted(event_path.parent.glob("*_frames.jsonl"))), None)


def _file_digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def effective_review_signature(event_path):
    """Fingerprint small commit markers and the immutable event/evidence inputs."""
    manual_marker = _manual_marker(event_path)
    manual_sig = _signature(manual_marker)
    snapshot_sig = None
    if manual_sig is not None:
        state = _publication(manual_marker, manual_sig)
        publication_id = state.get("publication_id") if isinstance(state, dict) else None
        if isinstance(publication_id, str) and _REVISION_ID.fullmatch(publication_id):
            snapshot_sig = _signature(_manual_snapshot(event_path, publication_id))
    ai_marker = event_path.with_name(AI_MARKER)
    ai_sig = _signature(ai_marker)
    ai_snapshot_sig = None
    if ai_sig is not None:
        index = _publication(ai_marker, ai_sig)
        revision_id = index.get("revision_id") if isinstance(index, dict) else None
        if isinstance(revision_id, str) and _REVISION_ID.fullmatch(revision_id):
            ai_snapshot_sig = (_signature(event_path.parent / "astra_revisions" / f"{revision_id}.json"),
                               tuple((p.name, _signature(p)) for p in sorted(event_path.parent.glob("*_evidence_manifest.json"))))
    frames = _source_frames(event_path) if ai_sig is not None or manual_sig is not None else None
    frames_sig = (frames.name, _signature(frames)) if frames is not None else None
    return manual_sig, snapshot_sig, ai_sig, ai_snapshot_sig, frames_sig


def find_reviewed_event_path(session_dir):
    """Avoid opening or parsing a raw document for unreviewed database sessions."""
    for marker in sorted(session_dir.glob(f"*{_MANUAL_STATE_SUFFIX}")):
        stem = marker.name.removesuffix(_MANUAL_STATE_SUFFIX)
        for name in (f"{stem}_events.json", f"{stem}.json"):
            path = session_dir / name
            if path.is_file():
                return path
    if (session_dir / AI_MARKER).is_file():
        for name in ("final_events.json", "events.json"):
            path = session_dir / name
            if path.is_file():
                return path
        return next((path for path in sorted(session_dir.glob("*_swing_events.json")) if path.is_file()), None)
    return None


def _manual_snapshot(event_path, publication_id):
    return event_path.parent / "manual_review_revisions" / f"{publication_id}.json"


def _matches_legacy_source(event_path, revision_path, state, original):
    # Legacy snapshots predate a digest of the raw events. Require the original
    # path identity, publication ordering, and the evaluated raw anchor/type pairs.
    paths = state.get("paths") or {}
    recorded_path = Path(paths.get("events") or "")
    if (recorded_path.name != event_path.name or recorded_path.parent.name != event_path.parent.name
            or event_path.stat().st_mtime_ns > revision_path.stat().st_mtime_ns):
        return False
    model_events = {row["event_id"]: row for row in original["events"]}
    pairs = (state.get("evaluation") or {}).get("events") or []
    for pair in pairs:
        event_id = pair.get("model_event_id")
        if event_id is None:
            continue
        model = model_events.get(event_id)
        if model is None or any(
            pair.get(f"model_{key}") != model.get(key)
            for key in ("start_frame", "contact_frame", "end_frame")
        ) or pair.get("predicted_stroke_type") != model.get("stroke_type"):
            return False
    return True


def _load_manual(event_path, original, marker_signature):
    state = _publication(_manual_marker(event_path), marker_signature)
    if not isinstance(state, dict) or state.get("status") != "finalized":
        return None
    publication_id = state.get("publication_id")
    if not isinstance(publication_id, str) or not _REVISION_ID.fullmatch(publication_id):
        return None
    revision_path = _manual_snapshot(event_path, publication_id)
    snapshot = _read_document(revision_path)
    documents = snapshot["documents"]
    if snapshot.get("publication_id") != publication_id or documents.get("state") != state:
        return None
    annotations, manual = documents["annotations"], documents["manual_events"]
    if (not state.get("validation", {}).get("metrics_finalizable")
            or not annotations.get("timeline_review_complete")
            or manual.get("document_type") != "manual_coach_events"
            or manual.get("session") != (original.get("session") or {})):
        return None
    raw_sha = _digest(original)
    source_sha = state.get("source_event_sha256")
    if source_sha is not None:
        if raw_sha != source_sha:
            return None
    elif not _matches_legacy_source(event_path, revision_path, state, original):
        return None
    frames_path = _source_frames(event_path)
    frames_sha = state.get("source_frames_sha256")
    if frames_sha is not None:
        if frames_path is None or _file_digest(frames_path) != frames_sha:
            return None
    elif frames_path is not None and frames_path.stat().st_mtime_ns > revision_path.stat().st_mtime_ns:
        return None
    annotation_sha = _digest(annotations)
    if (annotation_sha != state.get("annotation_sha256")
            or annotation_sha != manual.get("summary", {}).get("source_annotation_sha256")):
        return None

    valid = [row for row in annotations["events"] if row.get("valid_hit", True)]
    ordered = sorted(valid, key=lambda row: tuple(_annotation_frame(row, k) for k in ("start", "contact", "end")))
    if len(ordered) != len(manual["events"]):
        return None
    model_events = {row["event_id"]: row for row in original["events"]}
    next_id = max(model_events, default=0) + 1
    rows = []
    used_ids = set()
    used_annotations = set()
    for index, (annotation, event) in enumerate(zip(ordered, manual["events"]), start=1):
        source_id = annotation.get("source_event_id")
        provenance = event.get("review_provenance") or {}
        annotation_id = annotation.get("annotation_id") or f"manual-{index}"
        if (source_id != event.get("source_event_id")
                or provenance.get("annotation_id") != annotation.get("annotation_id")
                or provenance.get("annotation_sha256") != annotation_sha
                or annotation_id in used_annotations
                or event.get("stroke_type") != (annotation.get("actual_stroke_type") or "Unclear")
                or any(_annotation_frame(annotation, key) != event.get(f"{key}_frame")
                       for key in ("start", "contact", "end"))):
            return None
        if source_id is not None and (type(source_id) is not int or source_id not in model_events):
            return None
        event_id = source_id if source_id is not None else next_id
        next_id += source_id is None
        if event_id in used_ids:
            return None
        used_ids.add(event_id)
        used_annotations.add(annotation_id)
        row = dict(event, event_id=event_id, annotation_id=annotation_id)
        # Older snapshots copied the raw event's cached metric and freeze fields.
        row["extended_biomechanics"] = (row.get("biomechanics") or {}).get("extended_biomechanics") or {}
        original_contact = model_events.get(source_id, {}).get("contact_frame")
        if row.get("contact_status") == "confirmed" and row.get("contact_frame") != original_contact:
            row["contact_status"] = "candidate"
        if row.get("impact_freeze_source_frame_id") != row.get("contact_frame"):
            row.pop("impact_freeze_path", None)
            row.pop("impact_freeze_url", None)
            row.pop("snapshots", None)
        # A valid-hit annotation supersedes a copied model shadow classification.
        row["is_shadow_swing"] = False
        if row.get("contact_status") == "shadow_swing":
            row["contact_status"] = "unknown"
        rows.append(row)
    revision_id = _digest({"source_sha256": raw_sha, "manual": manual})
    return dict(manual, events=rows, revision_id=revision_id, publication_id=publication_id)


def _annotation_frame(row, key):
    return (row.get("frames") or {}).get(key, row.get(f"{key}_frame"))


def _delivery_revision(review, source):
    revision_id = review["revision_id"]
    rows = []
    identities = set()
    for event in review["events"]:
        event_id = event["event_id"]
        if type(event_id) is not int or event_id < 0 or event_id in identities:
            raise ValueError("revision event identity is invalid")
        identities.add(event_id)
        item = dict(event)
        provenance = item.get("review_provenance") or {}
        if provenance.get("mode") in ("astra_recomputed", "human_post_review"):
            item["annotation_id"] = provenance.get("annotation_id")
            item["extended_biomechanics"] = (item.get("biomechanics") or {}).get("extended_biomechanics") or {}
            item["is_shadow_swing"] = False
            if item.get("contact_status") == "shadow_swing":
                item["contact_status"] = "unknown"
        item = normalize_swing_event_for_delivery(item)
        item.update(event_revision_id=revision_id, event_revision_source=source,
                    event_publication_id=review.get("publication_id", revision_id))
        rows.append(item)
    return dict(review, events=rows, revision_source=source)


def _resolve_review(event_path, original, signature):
    manual, snapshot, ai, _, _ = signature
    if manual is not None and snapshot is not None:
        try:
            review = _load_manual(event_path, original, manual)
            if review is not None:
                return _delivery_revision(review, "manual")
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
    if ai is not None:
        try:
            from astra_review import load_effective_ai

            review = load_effective_ai(event_path.parent, original)
            if review is not None:
                return _delivery_revision(review, "ai")
        except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError):
            pass
    return None


@lru_cache(maxsize=32)
def _cached_review(event_path, event_signature, review_signature):
    try:
        original = _read_document(event_path)
    except (OSError, ValueError):
        return None
    if not isinstance(original, dict):
        return None
    return _resolve_review(event_path, original, review_signature)


def load_effective_event_revision(event_path, *, signature=None):
    """Read the current validated manual or AI publication. None means use raw."""
    signature = signature if signature is not None else effective_review_signature(event_path)
    if signature[0] is None and signature[2] is None:
        return None
    return _cached_review(event_path, _signature(event_path), signature)


def event_reference(payload):
    """Link delivered event IDs to their source event, annotation, and publication."""
    return {
        "source_event_id": payload.get("source_event_id", payload.get("event_id")),
        "annotation_id": payload.get("annotation_id"),
        "event_revision_id": payload.get("event_revision_id"),
        "event_revision_source": payload.get("event_revision_source", "raw"),
        "event_publication_id": payload.get("event_publication_id"),
    }
