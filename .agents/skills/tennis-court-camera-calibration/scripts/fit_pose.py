"""Offline seven-point pose fit. Output a diagnostic report only, never edit profiles."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), 'missing or nonnumeric observation')
    return float(value)


def vector(values):
    require(isinstance(values,list) and len(values)==2, 'expected a pair of coordinates')
    return np.array([number(v) for v in values])


def fit(data, stream, tolerance_m):
    from swing_camera import ideal_point, projection
    require(stream and stream == data['stream_id'], 'stream mismatch')
    size = vector(data['image_size'])
    require(np.all(size>0) and all(type(n) is int for n in data['image_size']), 'invalid size')
    h, gate = number(data['camera_height_m']), number(data['tolerance_px'])
    require(h>0 and 0<gate<=10 and 0<=tolerance_m<math.inf, 'invalid height or tolerance')
    free = data.get('camera_pitch_deg') is None
    fixed = None if free else math.radians(number(data['camera_pitch_deg']))
    require(free or 0<fixed<math.pi/2, 'pitch must be downward from horizontal')
    lens, obs = data['intrinsics'], data['observations']
    f, k = number(lens['f_px']), number(lens['k1'])
    pp = vector(lens['principal_point_px'])
    require(f>0 and np.all((pp>=0)&(pp<size)), 'invalid intrinsics')
    require(not any(lens.get(n,0) for n in ('k2','k3','p1','p2')), 'only k1 is supported')
    require(all(ideal_point(data, (x,y)) is not None for x in (0,size[0]-1)
                for y in (0,size[1]-1)), 'distortion not invertible to image corners')
    def pixel(point):
        p = vector(point)
        require(np.all((p>=0)&(p<size)), 'pixel outside the original image')
        return p
    measured = {n:number(data['ground_distances_m'][n]) for n in ('AB','BC','CD','AD','AC','BD')}
    w, near = measured['AB'], measured['CD']
    inset = (w-near)/2
    side = (measured['AD']+measured['BC'])/2
    require(min(measured.values())>0 and side>abs(inset), 'impossible ground dimensions')
    length = math.sqrt(side**2-inset**2)
    floor = np.array([[0,0,0],[w,0,0],[w-inset,length,0],[inset,length,0]],float)
    model = {n:math.dist(*(floor['ABCD'.index(c)] for c in n)) for n in measured}
    delta = {n:model[n]-measured[n] for n in model}
    require(max(map(abs,delta.values()))<=tolerance_m+1e-9,
            f'six distances inconsistent with an isosceles trapezoid, model minus measured (m) {delta}')
    seen = np.array([pixel(obs['front_px'][n]) for n in 'ABC']+
                    [pixel(obs['mirror_px'][n]) for n in 'ABCD'])
    def winding(a,b,c):
        u, v = b-a, c-b
        return u[0]*v[1]-u[1]*v[0]
    mirror = list(seen[3:])*2
    require(winding(*seen[:3])>0 and all(winding(*mirror[i:i+3])<0 for i in range(4)),
            'check raw unflipped ABC and mirror ABCD identities, winding or degeneracy')
    def predict(q):
        yaw, roll, x, y, theta, distance, tilt = q[:7]
        pitch = q[7] if free else fixed
        sin, cos = math.sin, math.cos
        right = np.array([cos(yaw),sin(yaw),0.])
        forward = np.array([cos(pitch)*sin(yaw),-cos(pitch)*cos(yaw),sin(pitch)])
        axis = cos(roll)*right+sin(roll)*np.cross(forward,right)
        rot = np.stack((axis,np.cross(forward,axis),forward))
        n = np.array([sin(theta)*cos(tilt),cos(theta)*cos(tilt),sin(tilt)])
        reflected = floor-2*np.outer(floor@n-distance,n)
        rays = (np.vstack((floor[:3],reflected,floor[3:]))-[x,y,-h])@rot.T
        xy = rays[:,:2]/np.maximum(rays[:,2:],1e-6)
        return pp+f*xy*(1+k*np.sum(xy**2,axis=1,keepdims=True)), rays[:,2], n
    def residual(q):
        return (predict(q)[0][:7]-seen).ravel()
    # Centered initialization in court coordinates. Never seed from a prior court's fit.
    z0 = f*w/np.linalg.norm(seen[1]-seen[0])
    starts = [math.radians(a) for a in (12,30,55)] if free else [fixed]
    candidates = []
    for pitch in starts:
        y0 = max(length*1.2,(z0-h*math.sin(pitch))/math.cos(pitch))
        for yaw in (-.25,.25):
            initial = [yaw,0.,w/2,y0,0.,-length/2,0.] + ([pitch] if free else [])
            result = least_squares(residual,initial, max_nfev=1000, ftol=1e-12, xtol=1e-12, gtol=1e-12)
            q = result.x
            pred, depths, normal = predict(q)
            angle = q[7] if free else fixed
            if (result.success and np.all(depths>0) and 0<angle<math.pi/2
                    and np.all(np.abs(q[[0,1,4,6]]) < math.pi/2) and q[3]>length
                    and min(floor@normal)>q[5] and np.dot(normal,[q[2],q[3],-h])>q[5]):
                candidates.append(result)
    require(candidates,'no physically plausible solution for this camera-facing layout')
    best = min(candidates,key=lambda r:r.cost)
    require(np.linalg.matrix_rank(best.jac)==len(best.x),'rank-deficient pose')
    q = best.x
    pred, depths, normal = predict(q)
    names = ['yaw_rad','roll_rad','camera_x_m','camera_y_m','mirror_azimuth_rad',
             'mirror_offset_m','mirror_tilt_rad']
    pitch = math.degrees(q[7]) if free else data['camera_pitch_deg']
    profile = dict(data, schema='tennis.camera-geometry-reference.v1',usage='swing_horizontal_estimate',
                   pitch_reference='optical_axis_down_from_horizontal',ground_model='isosceles_trapezoid',
                   camera_pitch_deg=pitch, fit=dict(zip(names,q.tolist())),ground_distances_m=model,
                   correspondence_confirmed=False, accuracy_validated=False)
    audit = projection(profile)
    err = np.linalg.norm(pred[:7]-seen,axis=1)
    require(np.isclose(max(err),audit['max_reprojection_px']),'runtime projection mismatch')
    wall = (np.dot(normal[:2],q[2:4])-q[5])/np.linalg.norm(normal[:2])
    checks = []
    if audit['eligible']:
        for check in data.get('check_points',[]):
            p = pixel(check['front_px'])
            xy = vector(check['xy_m'])
            require(np.min(np.linalg.norm(seen[:3]-p,axis=1))>1e-6 and
                    np.min(np.linalg.norm(floor[:,:2]-xy,axis=1))>1e-6,'fit point reused as check')
            v = np.array(audit['fitted_image_to_ground'])@np.r_[ideal_point(data,p),1.]
            require(v[2]>0,'check ray does not intersect floor in front of camera')
            checks.append(dict(measured_xy_m=xy.tolist(),predicted_xy_m=(v[:2]/v[2]).tolist(),
                               error_cm=100*np.linalg.norm(v[:2]/v[2]-xy)))
    return dict(stream_id=stream,image_size=size.astype(int).tolist(),camera_height_m=h,
                camera_pitch_deg=pitch,pitch_fitted=free,fit=profile['fit'],wall_depth_m=wall,
                ground_model_m=model,model_minus_measured_m=delta,
                errors_px=dict(zip(['A','B','C','Am','Bm','Cm','Dm'],err.tolist())),
                rms_px=audit['rms_reprojection_px'],max_px=audit['max_reprojection_px'],
                tolerance_px=gate,within_gate=audit['eligible'],predicted_front_D_px=pred[7].tolist(),
                unused_D_error_px=(float(np.linalg.norm(pred[7]-pixel(obs['front_px']['D'])))
                                   if 'D' in obs['front_px'] else None),
                checks=checks,checks_requested=len(data.get('check_points',[])),
                accuracy_validated=False,diagnostic_only=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--stream',required=True)
    parser.add_argument('--distance-tol-m',type=float,default=0,help='declared measurement tolerance in m')
    args = parser.parse_args()
    if not Path('swing_camera.py').is_file():
        parser.error('Run from the Tennis Analyzer repository root')
    sys.path.insert(0,str(Path.cwd()))
    try:
        report = fit(json.loads(args.input.read_text(encoding='utf-8')), args.stream, args.distance_tol_m)
        print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        if not report['within_gate']:
            sys.exit(2)
    except (ValueError,TypeError,KeyError,OSError,ArithmeticError,np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
