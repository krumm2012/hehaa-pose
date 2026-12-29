"""Diagnostic K and k1 from selected, rectilinear checkerboard observations."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv', type=Path, help='file,frame,col,row,u_px,v_px')
    ap.add_argument('--size', type=int, nargs=2, required=True, metavar=('W', 'H'))
    ap.add_argument('--corners', type=int, nargs=2, required=True, metavar=('COLS', 'ROWS'))
    ap.add_argument('--ratio', type=float, required=True, help='horizontal / vertical grid pitch')
    ap.add_argument('--initial-f', type=float, help='optional initialization in px')
    ap.add_argument('--iterations', type=int, default=200)
    a = ap.parse_args()
    w, h = a.size
    nx, ny = a.corners
    if min(w,h,nx,ny) < 2 or not np.isfinite(a.ratio) or a.ratio <= 0:
        ap.error('Invalid size, grid or pitch ratio')
    groups = defaultdict(dict)
    with a.csv.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            tag = row['file'], int(row['frame'])
            cell = float(row['col']), float(row['row'])
            x, y = float(row['u_px']), float(row['v_px'])
            if cell in groups[tag] or not (0 <= x < w and 0 <= y < h):
                ap.error(f'Duplicate or invalid observation in {tag}')
            groups[tag][cell] = x, y
    grid = [(x,y) for y in range(ny) for x in range(nx)]
    if len(groups)<3 or any(set(g)!=set(grid) for g in groups.values()):
        ap.error('Need at least three complete board poses with zero-based indices')
    images = [np.float32([g[k] for k in grid]) for g in groups.values()]
    if len({p.tobytes() for p in images}) != len(images):
        ap.error('Repeated board coordinates')
    obj = np.float32([(a.ratio*x,y,0.) for x,y in grid])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST |
             cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_USE_QR)
    seed = a.initial_f if a.initial_f is not None else w*.75
    if not np.isfinite(seed) or seed <= 0 or a.iterations < 1:
        ap.error('Invalid focal length or iteration limit')
    def solve(frames, limit=a.iterations):
        k = np.float64([[seed,0,w/2],[0,seed,h/2],[0,0,1]])
        rms, k, dist, _, _ = cv2.calibrateCamera(
            [obj]*len(frames), frames, (w,h), k, np.zeros(5), flags=flags,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, limit, 1e-10))
        return rms, k[0,0], dist.flat[0]
    rms, f, k1 = solve(images)
    if not (np.isfinite([rms,f,k1]).all() and f>0):
        ap.error('Invalid solution')
    loo = [solve(images[:i]+images[i+1:])[1] for i in range(len(images))] if len(images)>3 else []
    coverage = cv2.contourArea(cv2.convexHull(np.vstack(images))) / (w*h)
    def invertible(focal, k):
        return bool(k>=0 or np.hypot(w/2,h/2)/focal < 2/3/np.sqrt(-3*k))
    sweep = []
    for n in sorted({70,100,200,400,a.iterations}):
        err, focal, k = solve(images,n)
        sweep.append(dict(iterations=n,rms_px=err,f_px=focal,k1=k,corners_invertible=invertible(focal,k)))
    result = dict(initial_f_px=seed,iterations=a.iterations,iteration_sweep=sweep,
                  image_size=a.size, poses=len(images), hull_fraction=coverage,
                  training_rms_px=rms, leave_one_out_f_px=loo, grid_pitch_ratio=a.ratio,
                  intrinsics=dict(f_px=f,principal_point_px=[w/2,h/2],k1=k1),
                  corners_invertible=invertible(f,k1),
                  accuracy_validated=False)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['corners_invertible']:
        raise SystemExit(2)


if __name__=='__main__':
    main()
