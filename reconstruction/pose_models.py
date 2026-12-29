"""Local-only offline pose engines. Never open a path supplied by a recording."""
from dataclasses import replace
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import cv2
import numpy as np

from . import rtmpose_asset
from .observations import VIEWS, points

ROOT = Path(__file__).resolve().parents[1]
# Use the workbench's existing device-compiled model when installed.
M_PACKAGE = ROOT / 'yolo26m-pose.mlpackage'
if not M_PACKAGE.exists():
    M_PACKAGE = ROOT / 'models/yolo26m-pose.mlpackage'
M_SHA256 = '8c4fa0c71335215f885a6aa42d0fdb1a9d67416382b44f2182c33f9b900f5dd1'
COCO = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle')


class Unavailable(Exception):
    """A short, non-sensitive reason suitable for the panel."""


class InsufficientROI(Exception):
    """One exposure has no reliable person crop. Do not disable the engine."""


def valid_crops(row, dual, size):
    """Only slice exactly the two original source crops captured for this exposure."""
    geometry = row.get('pose_input_geometry')
    if not isinstance(geometry, dict) or row.get('pose_observation_coordinate_space') != 'original_source_pixels':
        return False
    for v, key in zip(VIEWS, ('front_view', 'mirror_view')):
        item = geometry.get(v)
        if not isinstance(item, dict):
            return False
        rect, dims = item.get('source_crop'), item.get('coordinate_size')
        if (not isinstance(rect, list) or len(rect) != 4 or any(type(x) is not int for x in rect)
                or not isinstance(dims, list) or len(dims) != 2 or any(type(x) is not int or x <= 0 for x in dims)
                or dims != (dual.get(key) or {}).get('target_size') or item.get('source_pixels') is not True):
            return False
        x, y, end_x, end_y = rect
        if (not 0 <= x < end_x <= size[0] or not 0 <= y < end_y <= size[1]
                or item.get('crop_size') != [end_x-x, end_y-y] or item.get('pixels_size') != item['crop_size']):
            return False
    return True


class YoloM:
    def __init__(self, session, meta):
        from racket_pose_detector import model_digest
        if not M_PACKAGE.is_dir():
            raise Unavailable('model_missing')
        if model_digest(M_PACKAGE) != M_SHA256:
            raise Unavailable('digest_mismatch')
        from dual_pose_estimator import DualPoseEstimator
        from dual_view_manager import DualViewManager

        geometry = session['camera_geometry']
        mirror, roi = geometry['dual_view']['mirror_view'], geometry['roi']
        self.polygon = np.asarray(mirror['polygon'], np.float32) * np.asarray(meta['size'], np.float32)
        self.area = DualViewManager._resolve_player_area(SimpleNamespace(
            enabled=roi.get('enabled'), matched=True, match_method='stream_id',
            points=roi['points_px'], frame_size=meta['size'], configured_frame_size=roi.get('configured_frame_size'),
            mirror_view=mirror))
        self.model = DualPoseEstimator(model_path=str(M_PACKAGE), dominant_hand=meta['hand'],
                                       backend='coreml', compute_units='ALL', preprocess_mode='letterbox',
                                       stitched_single_pass=True)
        if self.model.backend != 'coreml' or self.model.model_front is None:
            self.model.close()
            raise Unavailable('coreml_unavailable')
        self.info = dict(sha256=M_SHA256, model=M_PACKAGE.name, backend='coreml', compute_units='ALL',
                         resize='direct_source', preprocess='letterbox', stitched=True)

    def infer(self, image, row, continuous):
        from dual_view_manager import DualViewCropInfo, DualViewFrame
        from kinematic_sequence import serialize_kinematic_views

        if not continuous:
            self.model.reset()
        inputs = row['pose_input_geometry']
        pixels, infos = {}, {}
        for view in VIEWS:
            data = inputs[view]
            x, y, x2, y2 = data['source_crop']
            crop = image[y:y2, x:x2]
            pixels[view] = cv2.flip(crop, 1) if view == 'back' else crop
            infos[view] = DualViewCropInfo(tuple(data['source_crop']), tuple(data['crop_size']),
                                           tuple(data['coordinate_size']), view == 'back')
        area = replace(self.area, searching=inputs['front'].get('player_search') is True) if self.area else None
        exposure = DualViewFrame(
            row['frame_id'], image, pixels['front'], pixels['back'], infos['front'], infos['back'],
            front_source_pixels=True, back_source_pixels=True, player_area=area,
            is_point_in_mirror_fn=lambda x, y: cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0)
        # Raw, source-space front/back only. No healed or fused biomechanics.
        return serialize_kinematic_views(self.model.estimate_dual_pose(exposure), all_joints=True)

    def close(self):
        self.model.close()


MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
FLIPPED_COCO = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)

# The torso scale is a multiple of the visible shoulder-to-hip length.
# The box scale is padding around all current, directly observed landmarks.
# Each recipe always runs both views together. Angles are in crop coordinates.
ARM_CROPS = {
    'torso': ('torso', 3.8, False, 0),
    'flip': ('box', 1.5, True, 0),
    'upper': ('torso', 2.9, True, 0),
    'tilt_left': ('torso', 3.8, True, -15),
    'tilt_right': ('torso', 3.8, True, 15),
    'across': ('box', 1.5, True, 30),
    'turn': ('box', 1.5, False, -15),
    'reach': ('box', 1.5, False, 30),
    'contrast_turn': ('box', 1.5, False, -15),
    'contrast_flip': ('box', 1.5, True, 0),
    'contrast_upper': ('torso', 2.9, False, 0),
    'contrast_torso': ('torso', 3.3, True, 0),
    'check_box': ('box', 1.25, True, 0),
    'check_wide': ('box', 1.5, False, 15),
    'check_torso': ('torso', 3.3, False, 0),
    'check_tilt': ('torso', 3.8, False, 15),
}


def _contrast(image):
    """Enhance luminance only. Both views keep the same source pixel grid."""
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(20, 12)).apply(ycc[:, :, 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def _prepare(image, row, view, padding=1.25, *, recipe=None, hand='right'):
    # Localize with direct observations from this exposure, never a preceding
    # detection or a failed identity. A full-frame view can contain
    # both the real player and the mirror, ambiguous for a top-down model.
    pose = row['pose_observations'][view]
    xy = points(pose, COCO, row['frame_id'], row['source_frame_size'])[0]
    if len(xy) < 5:
        raise InsufficientROI
    coords = np.asarray(list(xy.values()), dtype=np.float64)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    if hi[1]-lo[1] < 100 * image.shape[0]/1440:
        raise InsufficientROI
    kind, padding, flip, angle = ARM_CROPS[recipe] if recipe else ('box', padding, False, 0)
    if kind == 'torso':
        # Ignore the racket and the extrema of a possibly misidentified arm.
        shoulders = [xy[k] for k in ('left_shoulder', 'right_shoulder') if k in xy]
        hips = [xy[k] for k in ('left_hip', 'right_hip') if k in xy]
        lengths = [math.dist(xy[s+'shoulder'], xy[s+'hip']) for s in ('left_', 'right_')
                   if s+'shoulder' in xy and s+'hip' in xy]
        if len(shoulders)+len(hips) < 3 or not lengths or median(lengths) < 40*image.shape[0]/1440:
            raise InsufficientROI
        x, y = np.mean(shoulders, axis=0)*.53 + np.mean(hips, axis=0)*.47
        factor = 384. / (padding * median(lengths))
    else:
        x, y = (lo+hi)/2
        factor = 288. / (padding * max(hi[0]-lo[0], (hi[1]-lo[1])*.75))
    fx = factor
    if view == 'back':
        fx = -factor
        x -= 1.  # The horizontal flip of the source pixel grid is w-1-x.
    affine = np.array([[fx, 0., 144.-x*fx], [0., factor, 192.-y*factor]], np.float64)
    inverse = cv2.invertAffineTransform(affine)
    if flip:
        inverse[:, 2] += 287.*inverse[:, 0]
        inverse[:, 0] *= -1.
    if angle:
        rotation = np.eye(3)
        rotation[:2] = cv2.getRotationMatrix2D((144., 192.), angle if hand == 'right' else -angle, 1.)
        inverse = inverse @ rotation
        affine = cv2.invertAffineTransform(inverse)
    # Compose transforms before sampling to avoid a second image resampling.
    patch = cv2.warpAffine(image, affine, (288, 384), flags=cv2.INTER_LINEAR)
    if flip and not angle:
        patch = patch[:, ::-1]
    blob = (patch[:, :, ::-1].astype(np.float32)-MEAN)/STD
    return blob.transpose(2, 0, 1), inverse


def _decode(outputs, transforms, fid, *, flipped=False):
    x, y = outputs
    if (x.shape != (2, 17, 576) or y.shape != (2, 17, 768)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise Unavailable('invalid_output')
    if flipped:
        # A second flip for inference exchanges anatomical labels. The
        # original mirror-view normalization alone does not.
        x, y = x[:, FLIPPED_COCO], y[:, FLIPPED_COCO]
    uv = np.stack([np.argmax(x, axis=2), np.argmax(y, axis=2)], axis=2) * .5
    scores = np.minimum(x.max(axis=2), y.max(axis=2))
    views = {}
    for i, view in enumerate(VIEWS):
        mapped = cv2.transform(uv[i][None], transforms[i])[0]
        views[view] = {
            k: dict(x=float(u), y=float(v), confidence=min(1., float(score)), observed=bool(score >= .5),
                    source_frame_id=fid, confidence_source='simcc', recovered_from_mirror=False)
            for k, (u, v), score in zip(COCO, mapped, scores[i]) if score > 0
        }
    return views


class RTMPoseX:
    def __init__(self, session, meta):
        self.hand = meta.get('hand', 'right')
        path = rtmpose_asset.MODEL
        if not path.is_file():
            raise Unavailable('model_missing')
        if rtmpose_asset.digest(path) != rtmpose_asset.MODEL_SHA256:
            raise Unavailable('digest_mismatch')
        try:
            import onnxruntime as ort
        except ImportError:
            raise Unavailable('runtime_missing') from None

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        providers = [p for p in ('CoreMLExecutionProvider', 'CPUExecutionProvider')
                     if p in ort.get_available_providers()]
        self.model = ort.InferenceSession(str(path), options, providers=providers)
        self.input = self.model.get_inputs()[0].name
        self.info = dict(sha256=rtmpose_asset.MODEL_SHA256, model='RTMPose-X Body7 COCO-17',
                         runtime=ort.__version__, providers=self.model.get_providers(), batch=2,
                         input_wh=[288, 384], crop_padding=1.25, retry_padding=1.5, split_ratio=2, simcc_min=.5)

    def infer(self, image, row, continuous, *, wider=False, recipe=None):
        padding = self.info['retry_padding' if wider else 'crop_padding']
        if recipe and recipe.startswith('contrast_'):
            image = _contrast(image)
        crops, transforms = zip(*(_prepare(image, row, v, padding, recipe=recipe, hand=self.hand) for v in VIEWS))
        batch = np.ascontiguousarray(np.stack(crops))
        outputs = self.model.run(['simcc_x', 'simcc_y'], {self.input: batch})
        return _decode(outputs, transforms, row['frame_id'], flipped=bool(recipe and ARM_CROPS[recipe][2]))

    def close(self):
        self.model = None
