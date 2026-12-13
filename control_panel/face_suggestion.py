"""Opt-in local comparison. Comparison never persists face vectors or changes ownership."""
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from control_panel.video_context import local_source

DETECTOR = "face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface_2021dec.onnx"


def load_models(workspace):
    directory = Path(workspace) / "data/face_models"
    try:
        return (cv2.FaceDetectorYN.create(str(directory / DETECTOR), "", (320, 320), .85),
                cv2.FaceRecognizerSF.create(str(directory / RECOGNIZER), ""))
    except (cv2.error, AttributeError) as exc:
        raise ValueError("本机人脸模型不可用，请运行 scripts/install_face_models.sh") from exc


def single_face(image, detector, min_side=38):
    w = image.shape[1]
    scale = min(1., 1280/w)
    resized = cv2.resize(image, (round(w*scale), round(image.shape[0]*scale)), interpolation=cv2.INTER_AREA)
    detector.setInputSize(resized.shape[1::-1])
    _, faces = detector.detect(resized)
    if faces is None:
        return None
    # A comparable second face (including reflections) makes the frame ambiguous.
    faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
    face = faces[0].copy()
    if len(faces) > 1 and faces[1][2]*faces[1][3] >= face[2]*face[3]*.45:
        return None
    face[:14] /= scale
    if min(face[2:4]) < min_side:
        return None
    return face


def samples(path, detector, recognizer):
    cap = cv2.VideoCapture(str(path))
    result = []
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 3:
            return []
        for index in np.unique(np.linspace(0, count-1, 7).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = cap.read()
            if not ok:
                continue
            face = single_face(image, detector)
            if face is None:
                continue
            crop = recognizer.alignCrop(image, face)
            vector = recognizer.feature(crop).reshape(-1).copy()
            result.append(vector / max(float(np.linalg.norm(vector)), 1e-9))
    finally:
        cap.release()
    return result


def candidate(query, references):
    # Conservative nomination heuristics, not calibrated probabilities or identity proof.
    if len(query) < 3:
        return None
    ranked = []
    for player, vectors in references.items():
        if len(vectors) < 3:
            continue
        scores = np.asarray(query) @ np.asarray(vectors).T
        votes = np.median(scores, axis=1)
        ranked.append((float(np.median(votes)), int(np.sum(votes >= .48)), player))
    ranked.sort(reverse=True)
    if not ranked or ranked[0][0] < .48 or ranked[0][1] < 3:
        return None
    if len(ranked) > 1 and ranked[0][0]-ranked[1][0] < .10:
        return None
    return ranked[0][2]


def session_source(store, session_id):
    if any(r["session_id"] == session_id for r in store.list_sessions()):
        record = store.db.get_session_source_status().get(session_id, {})
        path = local_source(store.workspace, record.get("source_path"))
        if path:
            return path
    raise ValueError("该场次没有可用的本地原片，请在历史管理中手动核对。")


def suggest_player(store, source, exclude_session=None):
    visible = {s["session_id"]: s for s in store.list_sessions()}
    with store.db._lock, closing(store.db._connect()) as conn:
        rows = conn.execute("""
            SELECT a.player_id, a.session_id, s.source_path FROM player_history_avatars a
            JOIN sessions s ON a.session_id=s.session_id AND a.player_id=s.player_id
            WHERE a.player_id!='default'
        """).fetchall()
    refs = {r["player_id"]: local_source(store.workspace, r["source_path"]) for r in rows
            if r["session_id"] != exclude_session and
            visible.get(r["session_id"], {}).get("player_id") == r["player_id"]}
    if exclude_session:
        refs = {player:path for player,path in refs.items() if path and path != source
                and store._file_sha256(str(path)) != store._file_sha256(str(source))}
    if not any(refs.values()):
        return {"message": "暂无可用参考录像，请先在历史管理中为学员设置有本地原片的头像。"}
    models = load_models(store.workspace)
    query = samples(source, *models)
    if len(query) < 3:
        return {"message": "清晰的单人正脸不足 3 帧，请手选学员。"}
    vectors = {player: samples(path, *models) for player, path in refs.items() if path}
    player = candidate(query, vectors)
    if not player:
        return {"message": "未找到足够明确的头像匹配，请手选学员。"}
    return {"player_id": player}
