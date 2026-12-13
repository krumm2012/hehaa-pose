"""Source-bound 2D body/racket candidates and missing-observation diagnostics.

No inference, interpolation, 3D conversion or automatic technical scoring.
"""
import math
from collections import Counter
from statistics import median

POLICY = 'joint_racket_2d_v1'
VIEW_AMBIGUITY_RATIO = .005
RACKET_POINTS = ('butt_cap', 'grip_center', 'throat', 'sweet_spot', 'head_top', 'frame_left', 'frame_right')
BODY_POINTS = tuple(f'{side}_{joint}' for side in ('left', 'right')
                    for joint in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def qualified_point(point, frame_id, threshold=.5):
    if not isinstance(point, dict):
        return None, 'missing_point'
    if point.get('source_frame_id') != frame_id or type(point.get('source_frame_id')) is not int:
        return None, 'source_frame_mismatch'
    if (point.get('observed') is not True or point.get('recovered_from_mirror')
            or point.get('is_recovered') or point.get('measurement_eligible') is False):
        return None, 'derived_or_unobserved'
    if point.get('confidence_source') == 'unavailable':
        return None, 'score_unavailable'
    score = point.get('confidence')
    if not finite(score) or not 0 <= score <= 1:
        return None, 'invalid_score'
    if score < threshold:
        return None, 'low_score'
    if not finite(point.get('x')) or not finite(point.get('y')):
        return None, 'invalid_coordinates'
    return [point['x'], point['y']], None


def source_seconds(row):
    source = row.get('source_time') or {}
    if (source.get('schema_version') == 'tennis.source-time.v1'
            and source.get('source_frame_id') == row['frame_id']
            and source.get('source_kind') == 'video_file'
            and source.get('basis') == 'media_pts' and source.get('quality') == 'reported'
            and finite(source.get('timestamp_seconds')) and source['timestamp_seconds'] >= 0):
        return source['timestamp_seconds']
    return None


def declared_racket_view(item):
    """Honor explicit view metadata at both the observation and candidate level."""
    views = {("back" if v == "mirror" else v)
             for v in (item.get("view"), item.get("view_assignment"), item.get("association_view"))
             if v in ("front", "back", "mirror")}
    if len(views) > 1:
        return "conflict"
    return next(iter(views), None)


def current_racket_pose(row):
    """A stale or missing observation cannot be requalified by a projected wrist."""
    obs = row.get('racket_pose')
    fid = row.get('frame_id')
    if (not isinstance(obs, dict) or type(fid) is not int or fid < 0
            or type(obs.get('frame_id')) is not int or obs['frame_id'] != fid
            or type(obs.get('source_frame_id', fid)) is not int or obs.get('source_frame_id', fid) != fid
            or obs.get('status') != 'observed' or obs.get('observed', True) is not True
            or obs.get('recovered_from_mirror') or obs.get('is_recovered')
            or obs.get('measurement_eligible') is False
            or not isinstance(obs.get('candidates', []), (list, tuple))):
        return {}
    return obs


def eligible_racket_candidate(candidate, fid, view):
    return (isinstance(candidate, dict) and isinstance(candidate.get('keypoints'), dict)
            and candidate.get('source') == 'racket_pose_model' and candidate.get('observed') is True
            and not candidate.get('recovered_from_mirror') and not candidate.get('is_recovered')
            and candidate.get('coordinate_space', 'original_source_pixels') == 'original_source_pixels'
            and candidate.get('measurement_eligible') is not False
            and declared_racket_view(candidate) in (None, view)
            and type(candidate.get('source_frame_id')) is int and candidate['source_frame_id'] == fid
            and finite(candidate.get('confidence')) and .25 <= candidate['confidence'] <= 1)


def associate_rackets(row, bodies, size, distance_ratio=.05, ambiguity_ratio=VIEW_AMBIGUITY_RATIO):
    """Independent wrist/grip proximity candidates, rejecting duplicate view use."""
    fid = row['frame_id']
    obs = current_racket_pose(row)
    # Old unrendered journals can lack the original dimensions. Retain their
    # existing 220 px grip limit, without assuming a camera resolution.
    limit = math.hypot(*size) * distance_ratio if size else 220.
    margin = math.hypot(*size) * ambiguity_ratio if size else 22.
    candidates = obs.get('candidates', [])
    result = {}
    for view in ('front', 'back'):
        wrist_entries = [(side, bodies[view].get(side+'_wrist')) for side in ('left', 'right')]
        wrist_entries = [(s, w) for s, w in wrist_entries if w is not None]
        eligible = []
        reason = 'no_qualified_wrist' if not wrist_entries else 'no_qualified_racket_grip'
        if (wrist_entries and declared_racket_view(obs) in (None, view)
                and obs.get('coordinate_space') == 'original_source_pixels'):
            for index, candidate in enumerate(candidates):
                if not eligible_racket_candidate(candidate, fid, view):
                    continue
                grip, _ = qualified_point((candidate.get('keypoints') or {}).get('grip_center'), fid)
                if grip is None:
                    continue
                best_dist = float('inf')
                best_alignment = 0.0
                tip, _ = qualified_point((candidate.get('keypoints') or {}).get('throat'), fid)
                if tip is None:
                    tip, _ = qualified_point((candidate.get('keypoints') or {}).get('sweet_spot'), fid)
                for side, w in wrist_entries:
                    d = math.dist(w, grip)
                    if d < best_dist:
                        best_dist = d
                        elbow = bodies[view].get(side+'_elbow')
                        if elbow and tip:
                            arm_v = (w[0]-elbow[0], w[1]-elbow[1])
                            rkt_v = (tip[0]-grip[0], tip[1]-grip[1])
                            norm = math.hypot(*arm_v) * math.hypot(*rkt_v)
                            best_alignment = (arm_v[0]*rkt_v[0] + arm_v[1]*rkt_v[1]) / norm if norm > 1e-6 else 0.0
                        else:
                            best_alignment = 0.0
                if best_dist <= limit:
                    eligible.append((best_dist, -best_alignment, index))
        eligible.sort()
        selected_index = None
        selected_distance = None
        if eligible:
            if len(eligible) == 1:
                selected_distance, _, selected_index = eligible[0]
            elif eligible[1][0] - eligible[0][0] >= margin:
                selected_distance, _, selected_index = eligible[0]
            else:
                # Ambiguity tie-breaker using forearm alignment: if top candidate has distinctly
                # better anatomical collinearity with the arm, resolve the tie.
                align_diff = (-eligible[0][1]) - (-eligible[1][1])
                if align_diff >= 0.25 and (-eligible[0][1]) > 0:
                    selected_distance, _, selected_index = eligible[0]
        if selected_index is not None:
            result[view] = {'status':'proximity_candidate', 'candidate_index':selected_index,
                            'grip_wrist_distance_px':selected_distance, 'reason':None,
                            'person_assignment_verified':False}
        else:
            result[view] = {'status':'unavailable','candidate_index':None,
                            'reason':'ambiguous_grip_assignment' if eligible else reason}
    if (result['front']['candidate_index'] is not None
            and result['front']['candidate_index'] == result['back']['candidate_index']):
        for view in result:
            result[view] = {'status':'unavailable','candidate_index':None,
                            'reason':'same_candidate_competes_for_both_views'}
    return result


def angle(a, b, c):
    if any(p is None for p in (a, b, c)):
        return None
    u = (a[0]-b[0], a[1]-b[1]);v = (c[0]-b[0], c[1]-b[1])
    norm = math.hypot(*u)*math.hypot(*v)
    if norm <= 1e-9:
        return None
    return math.degrees(math.acos(max(-1, min(1, (u[0]*v[0]+u[1]*v[1])/norm))))


def line_angle(a, b):
    if a is None or b is None or math.dist(a,b) < 12:
        return None
    return math.degrees(math.atan2(b[1]-a[1], b[0]-a[0]))


def merge_dual_view_frame(row, bodies, rackets, assoc, candidates, image_size, max_affine_rmse=18.0):
    """Bidirectional dual-view merging for body joints and 7-point racket topology.

    Preserves strict single-view tracks untouched while producing a merged view:
    1. Solves bidirectional torso planar-affine transforms (back->front & front->back).
    2. Heals missing front/back body joints across views when torso alignment passes gate.
    3. Rescues unassociated 7-point racket candidates using cross-view healed wrists.
    4. Projects 7-point racket keypoints across views when one view is occluded/missing.
    """
    from mirror_geometry import estimate_cross_view_torso_transform, map_mirror_point_planar
    fid = row['frame_id']
    obs = current_racket_pose(row)
    valid_obs = obs.get('coordinate_space') == 'original_source_pixels'
    diag_len = math.hypot(*image_size)
    rescue_limit = diag_len * 0.065

    t_b2f = estimate_cross_view_torso_transform(
        bodies['back'], bodies['front'], direction='back_to_front', min_conf=0.20, allow_fallback=True
    )
    t_f2b = estimate_cross_view_torso_transform(
        bodies['front'], bodies['back'], direction='front_to_back', min_conf=0.20, allow_fallback=True
    )
    b2f_ok = t_b2f is not None and t_b2f.rmse <= max_affine_rmse
    f2b_ok = t_f2b is not None and t_f2b.rmse <= max_affine_rmse

    merged_body = {'front': {}, 'back': {}}
    body_provenance = {'front': {}, 'back': {}}
    joint_reproj_errors = {}

    for name in BODY_POINTS:
        f_pt = bodies['front'].get(name)
        b_pt = bodies['back'].get(name)
        # Front merged
        if f_pt is not None:
            merged_body['front'][name] = f_pt
            body_provenance['front'][name] = 'observed_front'
        elif b_pt is not None and b2f_ok:
            proj = map_mirror_point_planar(b_pt, affine_result=t_b2f)
            if proj is not None:
                merged_body['front'][name] = [round(proj[0], 2), round(proj[1], 2)]
                body_provenance['front'][name] = 'back_projected_to_front'
            else:
                merged_body['front'][name] = None
                body_provenance['front'][name] = 'missing'
        else:
            merged_body['front'][name] = None
            body_provenance['front'][name] = 'missing'

        # Back merged
        if b_pt is not None:
            merged_body['back'][name] = b_pt
            body_provenance['back'][name] = 'observed_back'
        elif f_pt is not None and f2b_ok:
            proj_b = map_mirror_point_planar(f_pt, affine_result=t_f2b)
            if proj_b is not None:
                merged_body['back'][name] = [round(proj_b[0], 2), round(proj_b[1], 2)]
                body_provenance['back'][name] = 'front_projected_to_back'
            else:
                merged_body['back'][name] = None
                body_provenance['back'][name] = 'missing'
        else:
            merged_body['back'][name] = None
            body_provenance['back'][name] = 'missing'

        if f_pt is not None and b_pt is not None and b2f_ok:
            proj = map_mirror_point_planar(b_pt, affine_result=t_b2f)
            if proj is not None:
                joint_reproj_errors[name] = round(math.dist(proj, f_pt), 2)

    # Step 3: Rescue unassociated native 7-point racket candidates using merged wrists
    used_indices = {assoc[v]['candidate_index'] for v in ('front', 'back') if assoc[v]['candidate_index'] is not None}
    merged_racket = {'front': dict(rackets['front']), 'back': dict(rackets['back'])}
    racket_provenance = {
        'front': 'observed_front' if assoc['front']['candidate_index'] is not None else 'missing',
        'back': 'observed_back' if assoc['back']['candidate_index'] is not None else 'missing',
    }
    rescued_candidate_index = {'front': None, 'back': None}

    if valid_obs and candidates:
        for view in ('front', 'back'):
            if (assoc[view]['candidate_index'] is not None or declared_racket_view(obs) not in (None, view)
                    or assoc[view].get('reason') in ('ambiguous_grip_assignment', 'same_candidate_competes_for_both_views')):
                continue
            wrists = [(s, merged_body[view].get(s + '_wrist')) for s in ('left', 'right')]
            wrists = [(s, w) for s, w in wrists if w is not None]
            if not wrists:
                continue
            best_cand = None
            for idx, cand in enumerate(candidates):
                if idx in used_indices:
                    continue
                if not eligible_racket_candidate(cand, fid, view):
                    continue
                kpts = cand.get('keypoints') or {}
                grip, _ = qualified_point(kpts.get('grip_center'), fid, threshold=0.35)
                if grip is None:
                    grip, _ = qualified_point(kpts.get('butt_cap'), fid, threshold=0.35)
                if grip is None:
                    continue
                for side, w in wrists:
                    d = math.dist(w, grip)
                    if d <= rescue_limit and (best_cand is None or d < best_cand[0]):
                        best_cand = (d, idx, cand)
            if best_cand is not None:
                _, r_idx, r_cand = best_cand
                kpts = r_cand.get('keypoints') or {}
                extracted = {}
                for name in RACKET_POINTS:
                    xy, _ = qualified_point(kpts.get(name), fid, threshold=0.35)
                    extracted[name] = xy
                if any(v is not None for v in extracted.values()):
                    merged_racket[view] = extracted
                    used_indices.add(r_idx)
                    rescued_candidate_index[view] = r_idx
                    racket_provenance[view] = (
                        'healed_wrist_candidate_rescue'
                        if body_provenance[view].get('right_wrist') != f'observed_{view}'
                        or body_provenance[view].get('left_wrist') != f'observed_{view}'
                        else 'relaxed_threshold_candidate_rescue'
                    )

    # Step 4: Cross-view 7-point racket projection when one view's racket is still missing.
    # Anchor relative racket vector (p - grip_center) to the destination wrist when available
    # so 3D torso-to-hand depth parallax under a 35-deg tilted camera is cancelled out.
    def _project_racket_cross_view(src_view, dst_view, tf, prov_tag):
        if tf is None:
            return
        src_rkt = merged_racket[src_view]
        dst_rkt = merged_racket[dst_view]
        src_grip = src_rkt.get('grip_center') or src_rkt.get('butt_cap')
        dst_wrist = merged_body[dst_view].get('right_wrist') or merged_body[dst_view].get('left_wrist')
        use_wrist_anchor = src_grip is not None and dst_wrist is not None
        sx, sy = tf.scale_x, tf.scale_y
        for name in RACKET_POINTS:
            if dst_rkt.get(name) is None and src_rkt.get(name) is not None:
                sp = src_rkt[name]
                if use_wrist_anchor:
                    px = dst_wrist[0] + sx * (sp[0] - src_grip[0])
                    py = dst_wrist[1] + sy * (sp[1] - src_grip[1])
                    dst_rkt[name] = [round(px, 2), round(py, 2)]
                else:
                    proj = map_mirror_point_planar(sp, affine_result=tf)
                    if proj is not None:
                        dst_rkt[name] = [round(proj[0], 2), round(proj[1], 2)]
                if dst_rkt.get(name) is not None and racket_provenance[dst_view] == 'missing':
                    racket_provenance[dst_view] = prov_tag

    if b2f_ok:
        _project_racket_cross_view('back', 'front', t_b2f, 'back_projected_to_front')
    if f2b_ok:
        _project_racket_cross_view('front', 'back', t_f2b, 'front_projected_to_back')

    racket_reproj_error = None
    if (rackets['front'].get('sweet_spot') is not None
            and rackets['back'].get('sweet_spot') is not None and b2f_ok):
        proj_ss = map_mirror_point_planar(rackets['back']['sweet_spot'], affine_result=t_b2f)
        if proj_ss is not None:
            racket_reproj_error = round(math.dist(proj_ss, rackets['front']['sweet_spot']), 2)

    return {
        'torso_transform_status': t_b2f.status if t_b2f is not None else 'unavailable',
        'torso_affine_rmse_px': t_b2f.rmse if t_b2f is not None else None,
        'scale_x': round(t_b2f.scale_x, 4) if t_b2f is not None else None,
        'scale_y': round(t_b2f.scale_y, 4) if t_b2f is not None else None,
        'merged_body': merged_body,
        'body_provenance': body_provenance,
        'merged_racket': merged_racket,
        'racket_provenance': racket_provenance,
        'rescued_candidate_index': rescued_candidate_index,
        'joint_reprojection_errors_px': joint_reproj_errors,
        'sweet_spot_reprojection_error_px': racket_reproj_error,
    }


def summarize_dual_view_fusion(frames):
    total = len(frames)
    if not total:
        return {}
    stats = {}
    for view in ('front', 'back'):
        for joint in ('right_wrist', 'left_wrist', 'right_elbow', 'left_elbow'):
            raw_n = sum(1 for f in frames if f['body'][view].get(joint) is not None)
            merged_n = sum(1 for f in frames if (f.get('dual_view_fusion') or {}).get('merged_body', {}).get(view, {}).get(joint) is not None)
            stats[f'{view}.body.{joint}'] = {
                'raw_frames': raw_n,
                'merged_frames': merged_n,
                'gained_frames': merged_n - raw_n,
                'raw_coverage': round(raw_n / total, 4),
                'merged_coverage': round(merged_n / total, 4),
            }
        raw_rkt = sum(1 for f in frames if f['racket'][view].get('sweet_spot') is not None)
        merged_rkt = sum(1 for f in frames if (f.get('dual_view_fusion') or {}).get('merged_racket', {}).get(view, {}).get('sweet_spot') is not None)
        rescued_rkt = sum(1 for f in frames if (f.get('dual_view_fusion') or {}).get('rescued_candidate_index', {}).get(view) is not None)
        projected_rkt = sum(
            1 for f in frames
            if (f.get('dual_view_fusion') or {}).get('racket_provenance', {}).get(view) in ('back_projected_to_front', 'front_projected_to_back')
        )
        stats[f'{view}.racket.sweet_spot'] = {
            'raw_frames': raw_rkt,
            'merged_frames': merged_rkt,
            'gained_frames': merged_rkt - raw_rkt,
            'rescued_native_candidate_frames': rescued_rkt,
            'cross_view_projected_frames': projected_rkt,
            'raw_coverage': round(raw_rkt / total, 4),
            'merged_coverage': round(merged_rkt / total, 4),
        }
    return stats


def analyze_frames(rows, image_size):
    from ball_observation_contract import measurement_ball
    ordered = sorted(rows, key=lambda r:r['frame_id'])
    ids = [r['frame_id'] for r in ordered]
    if any(type(fid) is not int or fid < 0 for fid in ids) or len(set(ids)) != len(ids):
        raise ValueError('Source frame identities must be unique nonnegative integers')
    times = [source_seconds(r) for r in ordered]
    dts = [b-a for a,b in zip(times,times[1:]) if a is not None and b is not None and b>a]
    cadence = median(dts) if dts else None
    frames = []
    for row, timestamp in zip(ordered,times):
        fid = row['frame_id'];bodies={};reasons={};tracks={}
        if row.get('pose_observation_coordinate_space') != 'original_source_pixels':
            observations = {}
        else:
            observations = row.get('pose_observations') or {}
        for view in ('front','back'):
            bodies[view] = {}
            for name in BODY_POINTS:
                xy, reason = qualified_point((observations.get(view)or{}).get(name),fid)
                bodies[view][name]=xy;key=f'{view}.body.{name}'
                tracks[key]=xy;reasons[key]=reason
        assoc=associate_rackets(row,bodies,image_size)
        candidates = current_racket_pose(row).get('candidates', [])
        metrics={};rackets={}
        for view in ('front','back'):
            index=assoc[view]['candidate_index'];rackets[view]={}
            candidate=candidates[index] if index is not None else {}
            for name in RACKET_POINTS:
                xy, reason = qualified_point((candidate.get('keypoints')or{}).get(name),fid)
                if index is None:reason=assoc[view]['reason']
                rackets[view][name]=xy;key=f'{view}.racket.{name}'
                tracks[key]=xy;reasons[key]=reason
            body=bodies[view];rkt=rackets[view]
            width=math.dist(body['left_shoulder'],body['right_shoulder']) if body['left_shoulder'] and body['right_shoulder'] else None
            if width is not None and width<12:width=None
            sh_mid=[(body['left_shoulder'][0]+body['right_shoulder'][0])/2,(body['left_shoulder'][1]+body['right_shoulder'][1])/2] if body['left_shoulder'] and body['right_shoulder'] else (body['left_shoulder'] or body['right_shoulder'])
            hip_mid=[(body['left_hip'][0]+body['right_hip'][0])/2,(body['left_hip'][1]+body['right_hip'][1])/2] if body['left_hip'] and body['right_hip'] else (body['left_hip'] or body['right_hip'])
            spine_len=math.dist(sh_mid,hip_mid) if sh_mid and hip_mid else None
            if spine_len is not None and spine_len<20:spine_len=None
            sh_spine_ratio=round(width/spine_len,3) if width is not None and spine_len is not None else None
            hip=line_angle(body['left_hip'],body['right_hip']);shoulder=line_angle(body['left_shoulder'],body['right_shoulder'])
            metrics[view]={'body_width_px':width,'spine_length_px':spine_len,'shoulder_spine_ratio':sh_spine_ratio,
                'hip_line_deg':hip,'shoulder_line_deg':shoulder,
                'hip_shoulder_projection_deg':abs((shoulder-hip+90)%180-90) if hip is not None and shoulder is not None else None,
                'shaft_image_angle_deg':line_angle(rkt['butt_cap'],rkt['head_top']),
                'grip_wrist_gap_body_widths':assoc[view].get('grip_wrist_distance_px')/width if width and index is not None else None}
            for side in ('left','right'):
                metrics[view][side+'_elbow_deg']=angle(body[side+'_shoulder'],body[side+'_elbow'],body[side+'_wrist'])
                metrics[view][side+'_knee_deg']=angle(body[side+'_hip'],body[side+'_knee'],body[side+'_ankle'])
        for view in ('front','back'):
            for group,names in (('arm_chain',('right_shoulder','right_elbow','right_wrist')),('left_arm_chain',('left_shoulder','left_elbow','left_wrist')),('torso',('left_hip','right_hip','left_shoulder','right_shoulder'))):
                key=f'{view}.complete.{group}';tracks[key]=[0,0] if all(bodies[view][name] is not None for name in names) else None;reasons[key]=None if tracks[key] is not None else 'incomplete_body_chain'
            key=f'{view}.complete.seven_points';tracks[key]=[0,0] if all(rackets[view][name] is not None for name in RACKET_POINTS) else None;reasons[key]=None if tracks[key] is not None else 'incomplete_associated_racket'
        ball, origin=measurement_ball(row)
        if origin != 'fresh_model_observation':ball=None
        tracks['ball']=ball;reasons['ball']=None if ball else 'no_qualified_active_ball'
        tracks['racket_detector_any'] = [0, 0] if candidates else None
        reasons['racket_detector_any']=None if tracks['racket_detector_any'] else 'no_raw_racket_candidate'
        for view in ('front','back'):
            metrics[view]['ball_sweetspot_distance_px']=math.dist(ball,rackets[view]['sweet_spot']) if view=='front' and ball is not None and rackets[view]['sweet_spot'] is not None else None
        fusion = merge_dual_view_frame(row, bodies, rackets, assoc, candidates, image_size)
        fw = metrics['front']['body_width_px'];bw = metrics['back']['body_width_px']
        sx = fusion.get('scale_x') or 1.48
        dv_turn = round(math.degrees(math.atan2(bw * sx, fw)), 1) if (fw and bw and fw >= 14 and bw >= 12) else None
        fusion['dual_view_turn_deg'] = dv_turn
        metrics['front']['dual_view_turn_deg'] = dv_turn
        metrics['back']['dual_view_turn_deg'] = dv_turn
        frame={'frame_id':fid,'source_seconds':timestamp,'body':bodies,'racket':rackets,'associations':assoc,
               'ball':ball,'metrics':metrics,'tracks':tracks,'missing_reasons':reasons,'dual_view_fusion':fusion}
        previous=frames[-1] if frames else None
        for view in ('front','back'):
            m=metrics[view];m.update(sweet_spot_speed_px_s=None,wrist_speed_px_s=None)
            dt=timestamp-previous['source_seconds'] if previous and timestamp is not None and previous['source_seconds'] is not None else None
            valid_dt=(dt is not None and cadence is not None and .25*cadence<dt<=3*cadence
                      and fid==previous['frame_id']+1)
            m['velocity_status']='qualified_source_interval' if valid_dt else 'missing_or_unstable_source_interval'
            for metric,point in (('sweet_spot_speed_px_s',view+'.racket.sweet_spot'),('wrist_speed_px_s',view+'.body.right_wrist')):
                a=previous['tracks'][point] if previous else None;b=tracks[point]
                if valid_dt and a is not None and b is not None:m[metric]=math.dist(a,b)/dt
        frames.append(frame)
    _compute_merged_kinematics(frames, cadence)
    return frames,cadence


def _compute_merged_kinematics(frames, cadence):
    """Compute spike-filtered, short-gap-bridged, central-difference speed curves on merged tracks."""
    n = len(frames)
    if not n or cadence is None:
        for f in frames:
            if 'dual_view_fusion' in f:
                f['dual_view_fusion']['kinematics'] = {
                    v: {'wrist_speed_px_s': None, 'sweet_spot_speed_px_s': None} for v in ('front', 'back')
                }
        return

    def _valid_step(i_prev, i_curr):
        f0, f1 = frames[i_prev], frames[i_curr]
        if f1['frame_id'] - f0['frame_id'] != i_curr - i_prev:
            return False, None
        t0, t1 = f0['source_seconds'], f1['source_seconds']
        if t0 is None or t1 is None or t1 <= t0:
            return False, None
        dt = t1 - t0
        span = i_curr - i_prev
        if not (0.25 * cadence * span < dt <= 3.0 * cadence * span):
            return False, None
        return True, dt

    for view in ('front', 'back'):
        scale_factor = 1.0 if view == 'front' else 0.68

        for kind, pt_name, out_key in (
            ('merged_body', 'right_wrist', 'wrist_speed_px_s'),
            ('merged_racket', 'sweet_spot', 'sweet_spot_speed_px_s'),
        ):
            is_racket = pt_name == 'sweet_spot'
            max_jump_px = (240.0 if is_racket else 125.0) * scale_factor
            spike_trigger_px = (75.0 if is_racket else 42.0) * scale_factor
            max_bridge_gap = 3 if is_racket else 2

            pts = []
            for f in frames:
                dv = f.get('dual_view_fusion') or {}
                p = (dv.get(kind) or {}).get(view, {}).get(pt_name)
                pts.append(list(p) if p is not None else None)

            # 1. Suppress 1-frame A->B->A teleportation spikes (including pre/post short-gap spikes)
            for i in range(1, n - 1):
                if pts[i] is None:
                    continue
                i_prev = next((p for p in range(i - 1, max(-1, i - 2 - max_bridge_gap), -1) if pts[p] is not None), None)
                i_next = next((q for q in range(i + 1, min(n, i + 2 + max_bridge_gap)) if pts[q] is not None), None)
                if i_prev is None or i_next is None or (i_next - i_prev) > (2 + max_bridge_gap):
                    continue
                ok1, dt1 = _valid_step(i_prev, i)
                ok2, dt2 = _valid_step(i, i_next)
                if not (ok1 and ok2):
                    continue
                d_in = math.dist(pts[i_prev], pts[i])
                d_out = math.dist(pts[i], pts[i_next])
                d_span = math.dist(pts[i_prev], pts[i_next])
                if max(d_in, d_out) > spike_trigger_px and (d_in + d_out) > 2.1 * max(10.0, d_span):
                    alpha = dt1 / (dt1 + dt2)
                    pts[i] = [
                        round(pts[i_prev][0] + alpha * (pts[i_next][0] - pts[i_prev][0]), 2),
                        round(pts[i_prev][1] + alpha * (pts[i_next][1] - pts[i_prev][1]), 2),
                    ]
                    dv_i = frames[i].get('dual_view_fusion') or {}
                    if pt_name == 'right_wrist':
                        dv_i['merged_body'][view][pt_name] = pts[i]
                        dv_i['body_provenance'][view][pt_name] = 'spike_suppressed_interp'
                    else:
                        dv_i['merged_racket'][view][pt_name] = pts[i]
                        dv_i['racket_provenance'][view] = 'spike_suppressed_interp'

            # 2. Bridge short motion-blur gaps (1-3 frames for racket sweet_spot, 1-2 for wrist)
            idx = 0
            while idx < n:
                if pts[idx] is not None:
                    idx += 1
                    continue
                g_start = idx
                while idx < n and pts[idx] is None:
                    idx += 1
                g_end = idx
                g_len = g_end - g_start
                if 1 <= g_len <= max_bridge_gap and g_start > 0 and g_end < n:
                    ok_span, dt_span = _valid_step(g_start - 1, g_end)
                    if ok_span and dt_span is not None:
                        p_a, p_b = pts[g_start - 1], pts[g_end]
                        dist_ab = math.dist(p_a, p_b)
                        if dist_ab <= max_jump_px * (g_len + 1):
                            t_a = frames[g_start - 1]['source_seconds']
                            # Check if internal timestamps are monotonic and well-spaced; otherwise use uniform index alpha
                            internal_ok = all(_valid_step(m - 1, m)[0] and _valid_step(m - 1, m)[1] >= 0.4 * cadence for m in range(g_start, g_end + 1))
                            for k in range(g_start, g_end):
                                tk = frames[k]['source_seconds']
                                alpha = (tk - t_a) / dt_span if (internal_ok and tk is not None) else (k - g_start + 1) / (g_len + 1)
                                pts[k] = [
                                    round(p_a[0] + alpha * (p_b[0] - p_a[0]), 2),
                                    round(p_a[1] + alpha * (p_b[1] - p_a[1]), 2),
                                ]
                                dv_k = frames[k].get('dual_view_fusion') or {}
                                if pt_name == 'right_wrist':
                                    dv_k['merged_body'][view][pt_name] = pts[k]
                                    dv_k['body_provenance'][view][pt_name] = 'short_gap_bridged'
                                else:
                                    dv_k['merged_racket'][view][pt_name] = pts[k]
                                    if dv_k['racket_provenance'].get(view) == 'missing':
                                        dv_k['racket_provenance'][view] = 'short_gap_bridged'

            # 3. Compute PTS-weighted central difference speed (eliminates 30ms/48ms PTS jitter sawtooth)
            raw_speeds = [None] * n
            min_step_dt = 0.80 * cadence
            for i in range(n):
                if pts[i] is None:
                    continue
                has_prev = i > 0 and pts[i - 1] is not None and _valid_step(i - 1, i)[0]
                has_next = i + 1 < n and pts[i + 1] is not None and _valid_step(i, i + 1)[0]
                if has_prev and has_next:
                    _, dt1 = _valid_step(i - 1, i)
                    _, dt2 = _valid_step(i, i + 1)
                    d1 = math.dist(pts[i - 1], pts[i])
                    d2 = math.dist(pts[i], pts[i + 1])
                    if d1 <= max_jump_px * 1.3 and d2 <= max_jump_px * 1.3:
                        raw_speeds[i] = (d1 + d2) / max(dt1 + dt2, 2.0 * min_step_dt)
                elif has_prev:
                    _, dt1 = _valid_step(i - 1, i)
                    d1 = math.dist(pts[i - 1], pts[i])
                    if d1 <= max_jump_px * 1.2:
                        raw_speeds[i] = d1 / max(dt1, min_step_dt)
                elif has_next:
                    _, dt2 = _valid_step(i, i + 1)
                    d2 = math.dist(pts[i], pts[i + 1])
                    if d2 <= max_jump_px * 1.2:
                        raw_speeds[i] = d2 / max(dt2, min_step_dt)

            # 4. 3-point [0.25, 0.50, 0.25] zero-phase smoothing over consecutive valid frames
            smoothed_speeds = [None] * n
            for i in range(n):
                if raw_speeds[i] is None:
                    continue
                s_prev = raw_speeds[i - 1] if (i > 0 and raw_speeds[i - 1] is not None and _valid_step(i - 1, i)[0]) else None
                s_next = raw_speeds[i + 1] if (i + 1 < n and raw_speeds[i + 1] is not None and _valid_step(i, i + 1)[0]) else None
                if s_prev is not None and s_next is not None:
                    smoothed_speeds[i] = round(0.25 * s_prev + 0.50 * raw_speeds[i] + 0.25 * s_next, 1)
                elif s_prev is not None:
                    smoothed_speeds[i] = round(0.35 * s_prev + 0.65 * raw_speeds[i], 1)
                elif s_next is not None:
                    smoothed_speeds[i] = round(0.65 * raw_speeds[i] + 0.35 * s_next, 1)
                else:
                    smoothed_speeds[i] = round(raw_speeds[i], 1)

            for i, f in enumerate(frames):
                dv = f.setdefault('dual_view_fusion', {})
                kin = dv.setdefault('kinematics', {'front': {}, 'back': {}})
                kin[view][out_key] = smoothed_speeds[i]
                kin[view]['raw_' + out_key] = round(raw_speeds[i], 1) if raw_speeds[i] is not None else None


def missing_runs(frames, key, minimum_length=3):
    """Observation gaps, split at absent journal IDs; never imply decoded loss."""
    runs=[];current=[]
    def close():
        if len(current)>=minimum_length:
            first,last=current[0],current[-1]
            runs.append({'track':key,'start_frame':first['frame_id'],'end_frame':last['frame_id'],
                         'count':len(current),'start_seconds':first['source_seconds'],'end_seconds':last['source_seconds'],
                         'pts_span_ms':(last['source_seconds']-first['source_seconds'])*1000
                         if first['source_seconds'] is not None and last['source_seconds'] is not None else None,
                         'reasons':dict(Counter(f['missing_reasons'].get(key) for f in current))})
    for f in frames:
        if current and f['frame_id']!=current[-1]['frame_id']+1:close();current=[]
        if f['tracks'].get(key) is None:current.append(f)
        else:close();current=[]
    close();return runs


def summarize(frames, events, expected_source_frame_count=None):
    keys=list(frames[0]['tracks']) if frames else []
    summary=[];runs=[]
    for key in keys:
        all_gaps=missing_runs(frames,key,1)
        gaps=[gap for gap in all_gaps if gap['count']>=3]
        for gap in gaps:
            gap['event_ids']=[e['event_id'] for e in events if gap['end_frame']>=e['start_frame'] and gap['start_frame']<=e['end_frame']]
            contact=[]
            for e in events:
                row=next((f for f in frames if f['frame_id']==e['contact_frame']),None)
                t=row['source_seconds'] if row else None
                if t is not None and gap['start_seconds'] is not None and gap['end_seconds'] is not None:
                    if gap['end_seconds']>=t-.12 and gap['start_seconds']<=t+.12:contact.append(e['event_id'])
            gap['near_contact_event_ids']=contact
            gap['priority']='contact_window' if contact else 'swing_window' if gap['event_ids'] else 'outside_event'
        runs.extend(gaps)
        n=sum(f['tracks'].get(key) is not None for f in frames)
        summary.append({'track':key,'qualified_frames':n,'total_frames':len(frames),
                        'coverage':n/len(frames) if frames else 0,'runs_ge_3':len(gaps),
                        'exactly_3':sum(g['count']==3 for g in gaps),'runs_1':sum(g['count']==1 for g in all_gaps),'runs_2':sum(g['count']==2 for g in all_gaps),'longest_run':max((g['count'] for g in all_gaps),default=0)})
    journal_gaps=[{'start_frame':a['frame_id']+1,'end_frame':b['frame_id']-1,'count':b['frame_id']-a['frame_id']-1}
                  for a,b in zip(frames,frames[1:]) if b['frame_id']>a['frame_id']+1]
    if expected_source_frame_count is not None:
        if type(expected_source_frame_count) is not int or expected_source_frame_count<0 or any(f['frame_id']>=expected_source_frame_count for f in frames):
            raise ValueError('Invalid decoded source frame count')
        missing=sorted(set(range(expected_source_frame_count))-{f['frame_id'] for f in frames})
        journal_gaps=[]
        for fid in missing:
            if journal_gaps and fid==journal_gaps[-1]['end_frame']+1:
                journal_gaps[-1]['end_frame']=fid;journal_gaps[-1]['count']+=1
            else:journal_gaps.append({'start_frame':fid,'end_frame':fid,'count':1})
    return {'tracks':summary,'observation_gaps_ge_3':runs,'journal_gaps':journal_gaps,'expected_source_frame_count':expected_source_frame_count,
            'dual_view_fusion':summarize_dual_view_fusion(frames),
            'semantics':'Point unavailable includes missing, low score, unverified assignment; not visibility truth or detector recall. PTS span is last-first, not exposure duration.',
            'accuracy_validated':False,'coach_eligible':False}


def summarize_event_2d_diagnostics(frames, event):
    """Gather source-bound image-plane reference measurements at the declared anchor."""
    from coach_rule_contract import evaluate_2d_observable_diagnostics

    def finish(summary):
        summary['coach_evaluation'] = evaluate_2d_observable_diagnostics(summary)
        return summary

    start, contact, end = (event.get(key) for key in ('start_frame', 'contact_frame', 'end_frame'))
    if (any(type(frame) is not int or frame < 0 for frame in (start, contact, end))
            or not start <= contact <= end or event.get('contact_status') not in ('candidate', 'confirmed')):
        return finish({'missing_reason': 'missing_qualified_contact_anchor'})
    event_rows = [row for row in frames if start <= row['frame_id'] <= end]
    by_id = {row['frame_id']: row for row in event_rows}
    contact_row = by_id.get(contact)
    times = [row.get('source_seconds') for row in event_rows]
    if (not contact_row or len(by_id) != len(event_rows) or any(not finite(t) for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        return finish({'missing_reason': 'missing_contact_frame_or_source_pts'})

    def metrics(row):
        return row['metrics']['front']

    def sweet_spot(row):
        return row['racket']['front'].get('sweet_spot')

    def complete_torso(row, view='front'):
        body = row['body'][view]
        return [body.get(key) for key in ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')]

    scale_samples = []
    shoulders = []
    dual_turns = []
    prep = [row for row in event_rows if row['frame_id'] <= contact]
    for row in prep:
        if any(pt is None for pt in complete_torso(row)):
            continue
        m = metrics(row)
        spine, width = m.get('spine_length_px'), m.get('body_width_px')
        if finite(spine) and spine > 25:
            scale_samples.append(max(width or 0, spine / 1.4))
        elif finite(width) and width > 20:
            scale_samples.append(width)
        rho = m.get('shoulder_spine_ratio')
        if finite(rho):
            shoulders.append(rho)
        span = m.get('dual_view_turn_deg')
        scale_x = row['dual_view_fusion'].get('scale_x')
        if finite(span) and finite(scale_x) and scale_x > 0:
            dual_turns.append(span)
    reference_scale = median(scale_samples) if scale_samples else None
    rho_min = min(shoulders) if shoulders else None
    rho_max = max(shoulders) if shoulders else None
    rho_delta = rho_max - rho_min if len(shoulders) >= 2 else None
    turn_span = max(dual_turns) - min(dual_turns) if len(dual_turns) >= 2 else None

    contact_xy = sweet_spot(contact_row)
    t_contact = contact_row['source_seconds']
    pre_window = [row for row in prep if t_contact - .48 - 1e-9 <= row['source_seconds']]
    pre_pts = [(row['frame_id'], sweet_spot(row)) for row in pre_window if sweet_spot(row) is not None]
    expected_pre = contact - pre_window[0]['frame_id'] + 1
    angle_deg = rise_px = lowest_frame = None
    if contact_xy is not None and len(pre_pts) >= 5 and len(pre_pts) / expected_pre >= .8:
        lowest_frame, lowest = max(pre_pts, key=lambda pt: pt[1][1])
        dy = max(0., lowest[1] - contact_xy[1])
        dx = abs(contact_xy[0] - lowest[0])
        rise_px = dy
        if dy > 0 or dx > 0:
            angle_deg = math.degrees(math.atan2(dy, dx))

    torso = complete_torso(contact_row)
    lateral = None
    if reference_scale is not None and contact_xy is not None and all(pt is not None for pt in torso):
        torso_x = sum(pt[0] for pt in torso) / len(torso)
        lateral = abs(contact_xy[0] - torso_x) / reference_scale

    # Report the wrist closest to the associated grip only when the contact
    # view is a forehand with an unambiguous hand; never default to the right arm.
    elbow = None
    grip = contact_row['racket']['front'].get('grip_center')
    if grip is not None and event.get('stroke_type') == 'Forehand':
        wrists = contact_row['body']['front']
        by_distance = sorted((math.dist(grip, wrists[side+'_wrist']), side)
                             for side in ('left', 'right') if wrists.get(side+'_wrist') is not None)
        if by_distance and (len(by_distance) == 1 or by_distance[1][0] - by_distance[0][0] >
                            .15 * (reference_scale or 0.0)):
            elbow = metrics(contact_row).get(by_distance[0][1] + '_elbow_deg')

    # The native journal wrist curve uses the right wrist. Compare it only
    # when grip proximity identifies that wrist; do not borrow gap-filled peaks.
    max_racket = max_wrist = racket_peak = wrist_peak = whip_ratio = sequence = None
    if elbow is not None and by_distance[0][1] == 'right':
        motion = [row for row in event_rows if -.20 - 1e-9 <= row['source_seconds'] - t_contact <= .08 + 1e-9]
        samples = [(row['frame_id'], metrics(row).get('sweet_spot_speed_px_s'),
                    metrics(row).get('wrist_speed_px_s')) for row in motion]
        if (len(samples) >= 3 and all(finite(racket) and finite(wrist) for _, racket, wrist in samples)
                and all(b[0] == a[0] + 1 for a, b in zip(samples, samples[1:]))):
            racket_peak, max_racket, _ = max(samples, key=lambda item: item[1])
            wrist_peak, _, max_wrist = max(samples, key=lambda item: item[2])
            if max_wrist > 80.:
                whip_ratio = max_racket / max_wrist
                sequence = wrist_peak <= racket_peak + 1

    def rounded(value, places):
        return round(value, places) if value is not None else None

    return finish({
        'reference_scale_px': rounded(reference_scale, 1),
        'contact_anchor_frame': contact,
        'contact_anchor_status': event['contact_status'],
        'contact_elbow_deg': rounded(elbow, 1),
        'brush_angle_deg': rounded(angle_deg, 1),
        'drop_depth_px': rounded(rise_px, 1),
        'drop_depth_ratio': rounded(rise_px / reference_scale, 2) if rise_px is not None and reference_scale else None,
        'lowest_racket_frame': lowest_frame,
        'contact_lateral_bw': rounded(lateral, 2),
        'shoulder_spine_min': rounded(rho_min, 3),
        'shoulder_spine_max': rounded(rho_max, 3),
        'shoulder_spine_contraction_delta': rounded(rho_delta, 3),
        'dual_view_turn_span_deg': rounded(turn_span, 1),
        'max_wrist_speed_px_s': max_wrist,
        'max_sweet_spot_speed_px_s': max_racket,
        'wrist_peak_frame': wrist_peak,
        'sweet_spot_peak_frame': racket_peak,
        'whip_amplification_ratio': rounded(whip_ratio, 2),
        'wrist_to_racket_sequential': sequence,
    })
