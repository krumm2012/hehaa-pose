"""Build an auditable replay from the frozen detector outputs, in a separate process."""
from collections import Counter
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import scipy

from image_motion_measurements import source_intervals
from joint_racket_2d_analysis import RACKET_POINTS
from session_evidence_bundle import sha256_file

from . import DEFAULT_POSE_MODE
from .body import BONES, reconstruct_body
from .evidence import load_bundle
from .head import head_markers
from .observations import VIEWS, observations
from .pose_review import review_poses
from .preview import previews
from .racket import DEFAULT_LENGTH_M, TEMPLATE, reconstruct_rackets, _connected
from .recovery import recover, review_trails
from .supplement import supported

POLICY = 'frozen_mirror_3d_v5'
TORSO = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')


def _distribution(values):
    a = list(values)
    return dict(n=len(a), median=float(np.median(a)) if a else None,
                p95=float(np.percentile(a, 95)) if a else None)


def _project(frame, camera):
    frame['reprojected'] = {}
    frame['residuals_px'] = {}
    if not frame['geometry_ok']:
        return
    names = list(frame['joints'])
    xyz = list(frame['joints'].values())
    racket = frame['racket']
    if racket:
        names.extend(RACKET_POINTS)
        xyz.extend(racket['points'])
    if not xyz:
        return
    for v, view in enumerate(VIEWS):
        projected = dict(zip(names, camera.project(xyz, v)))
        if view == 'back' and racket and racket['rim_swap']:
            # Dictionary keys refer to the model's observed names. The 3D
            # array itself stays in the physical template order.
            projected['frame_left'], projected['frame_right'] = projected['frame_right'], projected['frame_left']
        frame['reprojected'][view] = projected
        # Do not count monocular estimates or the held-out sweet spot as
        # observed stereo body joints.
        frame['residuals_px'][view] = {
            k: math.dist(projected[k], frame['body'][view][k]) for k in frame['joints']
            if k not in frame['estimated']
        }


def _motion(frames):
    last = None
    for i, f in enumerate(frames):
        f['shaft_step_deg'] = f['shaft_accel_rad_s2'] = None
        f['trail_link'] = False
        if not i or not f['racket'] or not frames[i-1]['racket'] or not _connected(frames[i-1], f):
            last = None
            continue
        a, b = frames[i-1]['racket'], f['racket']
        if a['mode'] != b['mode'] or a['wrist'] != b['wrist']:
            last = None
            continue
        p, q = (r['points'][4]-r['points'][0] for r in (a, b))
        cross = np.cross(p, q)
        sine = np.linalg.norm(cross)
        angle = math.atan2(sine, p @ q)
        f['shaft_step_deg'] = math.degrees(angle)
        if f['shaft_step_deg'] > 60:
            last = None
            continue
        f['trail_link'] = True
        dt = f['pts'] - frames[i-1]['pts']
        velocity = cross * (angle / max(sine, 1e-12)) / dt
        if last is not None:
            f['shaft_accel_rad_s2'] = float(2*np.linalg.norm(velocity-last[1])/(dt+last[0]))
        last = (dt, velocity)


def _bone_error(f, key, lengths):
    for a, b, name in BONES:
        if name in lengths and a in f[key] and b in f[key] and a in f['joints'] and b in f['joints']:
            if a not in f['estimated'] and b not in f['estimated']:
                yield abs(math.dist(f[key][a], f[key][b])-lengths[name])


def summarize(frames, audit):
    rackets = [f['racket'] for f in frames if f['racket']]
    lengths = audit.get('bone_priors_m', {})
    return dict(
        frames=len(frames), time_qualified=sum(f['pts'] is not None for f in frames),
        geometry_frames=sum(f['geometry_ok'] for f in frames),
        torso_frames=sum(all(k in f['joints'] for k in TORSO) for f in frames),
        paired_joints=sum(len(f['joints'])-len(f['estimated']) for f in frames),
        inferred_joints=sum(len(f['estimated']) for f in frames),
        head_markers=dict(Counter(f['head_marker']['method'] if f['head_marker'] else 'hidden'
                                  for f in frames)),
        joint_errors_px={view: _distribution(v for f in frames for v in f['residuals_px'].get(view, {}).values())
                         for view in VIEWS},
        bone_deviation_m={key: _distribution(v for f in frames for v in _bone_error(f, key, lengths))
                          for key in ('raw', 'joints')},
        stereo=sum(r['mode'] == 'stereo' for r in rackets),
        anchored=sum(r['mode'] == 'anchored' for r in rackets),
        anchored_by_view={v: sum(r['mode'] == 'anchored' and v in r['fit'] for r in rackets) for v in VIEWS},
        hidden=len(frames)-len(rackets),
        hidden_reasons=dict(Counter(f['racket_reason'] for f in frames if f['racket_reason'])),
        grip_gap_m=_distribution(r['grip_gap_m'] for r in rackets if r['grip_gap_m'] is not None),
        shaft_step_deg=_distribution(f['shaft_step_deg'] for f in frames if f['shaft_step_deg'] is not None),
        shaft_accel_rad_s2=_distribution(f['shaft_accel_rad_s2'] for f in frames
                                        if f['shaft_accel_rad_s2'] is not None),
        jumps=sum((f['shaft_step_deg'] or 0) > 60 for f in frames),
        racket_fit={mode: {
            view: {key: _distribution(r['fit'][view][key] for r in rackets
                                     if r['mode'] == mode and view in r['fit'])
                   for key in ('rms_px', 'head_px', 'grip_px', 'shaft_rms_px')}
            for view in VIEWS} for mode in ('anchored', 'stereo')},
        sweet_check_px={view: _distribution(r['withheld_px'][view] for r in rackets if view in r['withheld_px'])
                        for view in VIEWS})


def _version():
    root = Path(__file__).resolve().parent
    sources = sorted(root.glob('*.py')) + [root.parent/f for f in (
        'swing_camera.py', 'racket_identity.py', 'joint_racket_2d_analysis.py',
        'camera_geometry.py', 'image_motion_measurements.py', 'racket_pose_detector.py', 'racket_pose_regions.py',
        'pipeline/live_skeleton.py', 'dual_pose_estimator.py', 'dual_view_manager.py',
        'kinematic_sequence.py', 'pose_estimator_yolo26.py', 'coreml_rgb_runtime.py')]
    return dict(numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
                code_sha256=hashlib.sha256(''.join(sha256_file(p) for p in sources).encode()).hexdigest())


def build(manifest, length=DEFAULT_LENGTH_M, *, page=None, panel_root=None, refine_racket=False, pose_review=DEFAULT_POSE_MODE):
    return build_loaded(load_bundle(manifest, page, panel_root), length,
                        refine_racket=refine_racket, pose_review=pose_review)


def build_loaded(bundle, length=DEFAULT_LENGTH_M, *, refine_racket=False,
                 pose_review=DEFAULT_POSE_MODE, include_images=True):
    """Reuse an already checked bundle when the caller also needs its camera."""
    meta, rows, session, camera, video = bundle
    frames = observations(rows, meta['size'], session, meta['hand'], collect=True)
    for frame, row, interval in zip(frames, rows, source_intervals(rows)):
        frame['source_time'] = {k: row['source_time'].get(k) for k in (
            'source_frame_id', 'source_kind', 'basis', 'quality', 'timestamp_seconds',
            'exposure_time_verified', 'provider', 'reason')}
        frame['continuous'] = interval['basis'] == 'media_pts' and not interval['reason']
        frame['interval_reason'] = interval['reason'] if interval['basis'] == 'media_pts' else 'no_reported_pts'
    audit = reconstruct_body(camera, frames)
    audit = review_poses(meta, session, rows, camera, video, frames, audit, pose_review)
    audit['head_marker_prior'] = head_markers(camera, frames)
    meta['can_refine_racket'] = bool(camera and not audit.get('reason') and supported(meta, session))
    if refine_racket and not meta['can_refine_racket']:
        raise ValueError('本场缺少匹配的原片、标定或球拍模型，不能开启原片补检')
    reconstruct_rackets(camera, frames, length, keep_candidates=True)
    _motion(frames)
    recover(camera, frames, length, rows, video, meta, session, refine_racket)
    _motion(frames)
    meta['racket_comparison'] = review_trails(frames)
    for f in frames:
        _project(f, camera)
    for event in meta['events']:
        within = [f for f in frames if event['start_frame'] <= f['frame_id'] <= event['end_frame']]
        event['observed'] = len(within)
        event['stereo'] = sum(bool(f['racket'] and f['racket']['mode'] == 'stereo') for f in within)
        event['anchored'] = sum(bool(f['racket'] and f['racket']['mode'] == 'anchored') for f in within)
    if camera:
        audit.update(calibration=camera.audit, correspondence_confirmed=camera.profile.get('correspondence_confirmed') is True,
                     height_status=camera.profile.get('camera_height_status'), intrinsics_status=camera.profile['intrinsics'].get('status'),
                     projectors=camera.P, centers_m=camera.C, intrinsics=camera.K, k1=camera.k,
                     mirror_normal=camera.n, mirror_offset_m=camera.offset)
    meta.update(policy=POLICY, build=_version(), accuracy_validated=False, coach_eligible=False,
                new_inference=bool(meta.get('racket_supplement', {}).get('crops')
                                   or any(meta['pose_review'][s]['calls'] for s in ('m', 'x'))),
                geometry=audit, world='A_origin_X_AB_Y_toward_camera_Z_down_m',
                racket_length_m=length, racket_shape_assumed=True, racket_template_m=TEMPLATE*length,
                racket_points=RACKET_POINTS, summary=summarize(frames, audit))
    return dict(schema='tennis.motion-3d.v1', meta=meta, frames=frames,
                images=previews(video, meta, frames) if include_images else [])
