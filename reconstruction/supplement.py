"""Opt-in, original-video racket crops. Never import the resident model service."""
from pathlib import Path

import cv2
import numpy as np

from racket_pose_regions import SourceRegion, restore_source_observation

from .evidence import PAGE_SIZE
from .observations import VIEWS, add_region, adjacent
from .preview import decoded


# Only a known local package is executable. A manifest path is not executable input.
MODEL = (Path(__file__).resolve().parents[1] / 'models/racket_pose/candidates/bn-repaired-640-v1'
         / 'racket_pose_bounded_fp16_640.mlpackage')
DIGEST = '0dec1259f50b2cfb286f3ed5408a2f5f589749a0ddaf7a9b8a4139f29c1a025e'
SETTINGS = dict(backend='coreml', compute_units='ALL', imgsz=640, mode='shadow')
# (centre, native square at 2560-wide, degrees counterclockwise).
# The two crops can overlap. Each candidate is associated in the original
# frame after unrotation. No horizontal mirror flip is performed here.
PASSES = (
    (('front', 672, 270), ('back', 512, 90), ('back', 512, 270),
     ('front', 960, 180), ('front', 960, 90), ('front', 672, 180), ('front', 960, 270)),
    tuple(('back', 384, a) for a in (0, 90, 180, 270)) +
    tuple((v, w, a) for v, w in (('back', 448), ('front', 768)) for a in (45, 135, 225, 315)) +
    (('front', 672, 0), ('back', 640, 0)),
)
# Look between the original 45/90 degree passes during the fastest part
# of the swing. Wide crops can contain both views, even if centred on one.
CONTACT_PASS = tuple(
    (view, side, angle)
    for view, side, stride in (('front', 832, 15), ('front', 1088, 15), ('front', 1152, 30),
                               ('back', 384, 15), ('back', 512, 15))
    for angle in range(15, 360, stride) if angle % 90
)
# When neither a direct wrist depth nor a stereo fit was available, only a
# second view can rescue the frame. Search the wide crop at finer angles.
DEPTH_PASS = tuple(('front', 1152, a) for a in range(0, 360, 5) if (a-15) % 30)
# A new arm observation can move a crop, or invalidate an old grip depth.
# Outside contact windows, search only failed stereo fits on those exposures.
ARM_STAGE = 4
ARM_PASS = tuple(('front', width, angle) for width in (1088, 1152) for angle in range(15, 360, 30))
CONTACT_RADIUS_S = .12
CONTACT_RADIUS_FRAMES = 2
MAX_WINDOW_FRAMES = 20


def contact_window(frames, events):
    """Map eligible source neighbours to their nearest event offset in frames.

    Sampling hints only. A candidate contact is not a collision constraint.
    """
    contacts = {e['contact_frame'] for e in events
                if not e.get('is_shadow_swing') and type(e.get('contact_frame')) is int}
    if not contacts:
        return {}
    indices = {}
    for i, f in enumerate(frames):
        if f['frame_id'] not in contacts or f['pts'] is None:
            continue
        indices[i] = 0
        for step in (-1, 1):
            for offset in range(1, CONTACT_RADIUS_FRAMES+1):
                j = i+step*offset
                if (not 0 <= j < len(frames) or not adjacent(frames[min(j, j-step)], frames[max(j, j-step)])
                        or abs(frames[j]['pts']-f['pts']) > CONTACT_RADIUS_S):
                    break
                indices[j] = min(offset, indices.get(j, offset))
    return indices


def _eligible(f, wrist):
    return (f['geometry_ok'] and f['pts'] is not None and f['reuse_mode'] != 'stereo'
            and all(wrist in f['body'][v] for v in VIEWS))


def _missing_original_depth(frame, wrist):
    # A newly accepted wrist must not remove the denser stereo search
    # previously available to this exposure. Only the search budget is
    # inherited. All crops, association and fitting use the selected pose.
    original = frame.get('pose_review', {}).get('original')
    return bool(original and original['geometry_ok'] and wrist in original['joint_rejections']
                and all(wrist in original['body'][view] for view in VIEWS))


def _window_budget(frames, events, wrist):
    # Bound work even for overlapping or extremely dense event journals.
    # Prioritise the contact frame, then neighbours closest to each event.
    selected = set()
    skipped = 0
    pages = {}
    for i, offset in contact_window(frames, events).items():
        if _eligible(frames[i], wrist):
            pages.setdefault(i//PAGE_SIZE, []).append((offset, i))
    for indices in pages.values():
        selected.update(i for _, i in sorted(indices)[:MAX_WINDOW_FRAMES])
        skipped += max(0, len(indices)-MAX_WINDOW_FRAMES)
    return selected, skipped


def supported(meta, session):
    model = (session.get('models') or {}).get('racket_pose')
    return (meta['source_kind'] == 'video_file' and meta['hashes']['video_role'] == 'source_video'
            and isinstance(model, dict) and model.get('sha256') == DIGEST
            and all(model.get(k) == v for k, v in SETTINGS.items()) and MODEL.is_dir())


def _detector():
    from racket_pose_detector import RacketPoseDetector, model_digest
    if model_digest(MODEL) != DIGEST:
        raise ValueError('本地球拍模型与场次摘要不一致，无法补检')
    try:
        model = RacketPoseDetector(dict(SETTINGS, model_path=str(MODEL),
                                        confidence_threshold=.25, keypoint_threshold=.5))
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        raise ValueError('无法载入本地球拍模型，请使用已有记录复盘') from exc
    if model.digest != DIGEST:
        raise ValueError('球拍模型摘要已变化')
    return model


def _region(frame, view, wrist, size, width):
    center = frame['body'][view].get(wrist)
    if center is None:
        return None
    w, h = size
    side = min(w, h, max(1, round(width*w/2560)))
    x, y = (max(0, min(n-side, round(v-side/2))) for v, n in zip(center, size))
    return SourceRegion(view, (x, y, x+side, y+side))


def observe(detector, image, region, angle, row, size):
    side, height = region.size
    if side != height:
        raise ValueError('旋转补检需要正方形原图裁剪')
    center = (side-1)/2
    matrix = cv2.getRotationMatrix2D((center, center), angle, 1.)
    inverse = cv2.invertAffineTransform(matrix)
    crop = region.extract(image)
    if angle % 90:
        crop = cv2.warpAffine(crop, matrix, region.size, borderValue=(114, 114, 114))
    else:
        crop = np.ascontiguousarray(np.rot90(crop, angle//90))
    obs = detector.detect(crop, row['frame_id'], row['source_time'])
    for c in obs['candidates']:
        for point in c['keypoints'].values():
            point['x'], point['y'] = (inverse @ [point['x'], point['y'], 1.]).tolist()
        # Boxes have half-open edges. Undo rotation on all four corners
        # with a half-pixel offset relative to keypoint centres.
        a, b, d, e = c['box']
        corners = [inverse @ [x-.5, y-.5, 1.] for x in (a, d) for y in (b, e)]
        c['box'] = (np.r_[np.min(corners, axis=0), np.max(corners, axis=0)]+.5).tolist()
    return restore_source_observation(obs, region, size)


def supplement(video, rows, frames, meta, session, resolve):
    if not supported(meta, session):
        raise ValueError('原片补检仅支持有同版模型及原始视频的离线场次')
    size, hand = meta['size'], meta['hand']
    wrist = hand+'_wrist'
    window, skipped = _window_budget(frames, meta.get('events', ()), wrist)
    detail = dict(frames=0, crops=0, recipe=CONTACT_PASS, radius_seconds=CONTACT_RADIUS_S,
                  radius_frames=CONTACT_RADIUS_FRAMES, depth_recipe=DEPTH_PASS, depth_frames=0,
                  restored_wrist_frames=0,
                  max_frames_per_page=MAX_WINDOW_FRAMES, skipped_budget=skipped)
    stats = dict(frames=0, crops=0, recipe=PASSES, model_sha256=DIGEST, **SETTINGS, contact_window=detail,
                 stereo_by_stage=[0]*len(PASSES),
                 confidence_threshold=.25, keypoint_threshold=.5)
    model = None
    for i, image, _ in decoded(video, meta, frames):
        f = frames[i]
        if not _eligible(f, wrist):
            continue
        stats['frames'] += 1
        if model is None:
            model = _detector()
        fitted = False
        for stage, recipe in enumerate(PASSES, 1):
            for v, width, angle in recipe:
                region = _region(f, v, wrist, size, width)
                obs = observe(model, image, region, angle, rows[i], size)
                stats['crops'] += 1
                add_region(f['_options'], rows[i], f['body'], obs, region.metadata(size),
                           DIGEST, hand, angle=angle, stage=stage)
            if resolve(f, stage):
                stats['stereo_by_stage'][stage-1] += 1
                fitted = True
                break
        if (not fitted and i not in window
                and f.get('pose_review', {}).get('arm_review', {}).get('selected')):
            arm = stats.setdefault('arm_recheck', dict(frames=0, crops=0, stereo=0, recipe=ARM_PASS))
            arm['frames'] += 1
            # A rejected extra contour must never enable a monocular fallback.
            options = {v: list(f['_options'][v]) for v in VIEWS}
            for v, width, angle in ARM_PASS:
                region = _region(f, v, wrist, size, width)
                obs = observe(model, image, region, angle, rows[i], size)
                add_region(options, rows[i], f['body'], obs, region.metadata(size),
                           DIGEST, hand, angle=angle, stage=ARM_STAGE)
                arm['crops'] += 1
                stats['crops'] += 1
            if resolve(f, ARM_STAGE, options=options):
                arm['stereo'] += 1
        if i in window:
            # Keep the standard result reproducible, including the original
            # single-view confirmation pass. Never let these options leak in.
            detail['frames'] += 1
            options = {v: list(f['_options'][v]) for v in VIEWS}
            recipe = CONTACT_PASS
            missing = wrist not in f['joints'] or wrist in f['estimated']
            if missing or _missing_original_depth(f, wrist):
                detail['depth_frames'] += 1
                detail['restored_wrist_frames'] += not missing
                recipe += DEPTH_PASS
            for v, width, angle in recipe:
                region = _region(f, v, wrist, size, width)
                obs = observe(model, image, region, angle, rows[i], size)
                add_region(options, rows[i], f['body'], obs, region.metadata(size),
                           DIGEST, hand, angle=angle, stage=3)
                detail['crops'] += 1
                stats['crops'] += 1
            f['_window_options'] = options
    return stats
