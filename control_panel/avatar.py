"""Build a local thumbnail from an approved training reference, without embeddings."""
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

from control_panel.face_suggestion import DETECTOR, single_face
from control_panel.video_context import local_source


def _portrait(image, detector):
    face = single_face(image, detector, min_side=24)
    if face is None:
        return None
    x, y, width, height = face[:4]
    side = min(round(max(width, height) * 1.85), *image.shape[:2])
    left = max(0, min(round(x + width / 2 - side / 2), image.shape[1] - side))
    top = max(0, min(round(y + height * .46 - side / 2), image.shape[0] - side))
    # Prefer larger, front-facing detections to a profile at the edge of a frame.
    score = float(face[-1]) * width * abs(float(face[4] - face[6]))
    return score, image[top:top + side, left:left + side].copy()


def avatar_jpeg(workspace: Path, source, preview_url):
    model = workspace / "data/face_models" / DETECTOR
    detector = None
    if model.is_file():
        try:
            detector = cv2.FaceDetectorYN.create(str(model), "", (320, 320), .85)
        except (AttributeError, cv2.error):
            pass
    video = local_source(workspace, source)
    best = None
    if detector is not None and video:
        stream = cv2.VideoCapture(str(video))
        try:
            count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
            if count > 0:
                for index in np.unique(np.linspace(0, count - 1, 7).astype(int)):
                    stream.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, image = stream.read()
                    candidate = _portrait(image, detector) if ok else None
                    if candidate and (best is None or candidate[0] > best[0]):
                        best = candidate
        except cv2.error:
            pass
        finally:
            stream.release()
    # The preview comes from the server-side catalogue, never a client-supplied path.
    if not best and preview_url and preview_url.startswith("/artifacts/"):
        path = (workspace / unquote(preview_url[len("/artifacts/"):])).resolve()
        if workspace in path.parents and path.is_file():
            image = cv2.imread(str(path))
            if image is not None:
                if detector is not None:
                    try:
                        best = _portrait(image, detector)
                    except cv2.error:
                        pass
                if not best:
                    # Retain the approved preview if selecting a face would be ambiguous.
                    best = (0, image)
    if not best:
        return None
    photo = best[1]
    scale = 192 / max(photo.shape[:2])
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return encoded.tobytes() if ok else None
