#!/usr/bin/env python3
'''
Runs the real detection, depth and tracking code over frames written by extract_frames.py and
reports what the experiments in the plan ask for.

  python3 tools/replay_check.py frames/ --params config/ore_perception.yaml --save-debug out/

Prints: why blobs were rejected, how many ores each frame gave, the final named positions, the
spread of every ore over the recording, and how often a name jumped to a different place.
'''

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sc_task4a import core  # noqa: E402


def load_params(path):
    p = core.Params()
    if not path:
        return p
    import yaml
    raw = yaml.safe_load(open(path))['ore_perception_node']['ros__parameters']
    for kind in core.KINDS:
        flat = raw.get(f'hsv_{kind}')
        if flat:
            p.hsv[kind] = [(tuple(flat[i:i + 3]), tuple(flat[i + 3:i + 6])) for i in range(0, len(flat), 6)]
    for k, v in raw.items():
        if hasattr(p, k) and k != 'hsv':
            setattr(p, k, type(getattr(p, k))(v))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames')
    ap.add_argument('--params', default='')
    ap.add_argument('--save-debug', default='')
    a = ap.parse_args()
    p = load_params(a.params)
    meta = json.load(open(os.path.join(a.frames, 'meta.json')))
    K, R, t = meta['K'], np.array(meta['R']), np.array(meta['t'])
    files = sorted(glob.glob(os.path.join(a.frames, '*_color.png')))
    if not files:
        raise SystemExit('no frames found')
    if a.save_debug:
        os.makedirs(a.save_debug, exist_ok=True)

    tr = core.Tracker(p)
    tr.cam = t                      # same as the node: needed for the flat-plane step
    stats, rings, per_frame, history, jumps = {}, [], [], {}, 0
    last = {}
    for i, f in enumerate(files):
        bgr = cv2.imread(f)
        depth = np.load(f.replace('_color.png', '_depth.npy'))
        dets, shown = [], []
        trace = []
        for c in core.detect(bgr, p, stats, trace):
            xyz = core.face_point(c.mask, depth, K, R, t, p, stats)
            if xyz is not None:
                dets.append((c.kind, xyz))
                shown.append((c, xyz))
        for kind, u, v, area, ring_v, passed in trace:
            ok_depth = any(c.kind == kind and c.u == u and c.v == v for c, _ in shown)
            rings.append((kind, round(ring_v, 1), 'ore' if ok_depth else ('dark ring, failed depth/size' if passed else 'ring too bright')))
        tr.update(dets)
        per_frame.append(len(dets))
        names = tr.named()
        for n, q in names.items():
            history.setdefault(n, []).append(q)
            if n in last and np.hypot(q[0] - last[n][0], q[1] - last[n][1]) > 0.02:
                jumps += 1
            last[n] = q
        if a.save_debug and i % 10 == 0:
            out = bgr.copy()
            for c, xyz in shown:
                cnts, _ = cv2.findContours(c.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, cnts, -1, (0, 255, 255), 2)
                cv2.putText(out, f'{c.kind[:3]}', (c.u - 15, c.v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imwrite(os.path.join(a.save_debug, f'{i:04d}.png'), out)

    print(f'{len(files)} frames, image {meta["size"]}, depth {meta["depth_encoding"]}')
    print(f'blobs rejected (2D / 3D checks): {stats}')
    print(f'ores accepted per frame: min {min(per_frame)}, median {int(np.median(per_frame))}, max {max(per_frame)}')
    print('\nfinal named positions in base_link (median over the last window), spread = std of that median over the run:')
    for n in sorted(history):
        h = np.array(history[n])
        print(f'  {n:18s} x {h[-1][0]:+.4f}  y {h[-1][1]:+.4f}  z {h[-1][2]:+.4f}   '
              f'std x {h[:, 0].std() * 1000:.1f} mm  y {h[:, 1].std() * 1000:.1f} mm  z {h[:, 2].std() * 1000:.1f} mm')
    print('\nevery track (ores AND any static false blob), with its height and raw noise of single detections in mm.')
    print('A false blob that is seen in every frame has as many hits as a real ore: compare the heights.')
    for kind, tl in tr.tracks.items():
        for tk in sorted(tl, key=lambda x: -x.hits):
            sm = np.array(tk.samples)
            print(f'  {kind:11s} track at x {tk.pos[0]:+.3f} y {tk.pos[1]:+.3f} z {tk.pos[2]:+.3f}  hits {tk.hits:4d}  '
                  f'std x {sm[:, 0].std() * 1000:5.1f}  y {sm[:, 1].std() * 1000:5.1f}  z {sm[:, 2].std() * 1000:5.1f}')
    missing = [f'{k}_ore_{n}' for k in core.KINDS for n in (1, 2) if f'{k}_ore_{n}' not in history]
    print(f'\nmissing names: {missing or "none"}')
    print(f'name jumps larger than 2 cm: {jumps}   (want 0)')
    zs = [h[-1][2] for h in history.values()]
    if zs:
        spread = max(zs) - min(zs)
        print(f'height of the named ores: min {min(zs):.4f}  max {max(zs):.4f}  (spread {spread * 100:.1f} cm)')
        if spread > 0.03:
            print('  WARNING: the named ores are not at one height. If the ores stand on one flat surface, a false blob '
                  'is among them: check the track list above and the height_tol / z_min / z_max settings.')
    if len(history) > 6:
        print(f'  WARNING: {len(history)} names, expected at most 6')
    print('("ores accepted per frame" above counts every blob that passed the per-frame checks, false ones included;')
    print(' the tracker drops false ones when it names the ores.)')
    print('\nring brightness (V) of accepted vs rejected blobs, to choose ring_v_max:')
    print(f'  (ring_v_max is {p.ring_v_max}; blobs above it are dropped)')
    for label in ('ore', 'dark ring, failed depth/size', 'ring too bright'):
        v = [r for _, r, o in rings if o == label]
        if v:
            print(f'  {label:30s} n {len(v):5d}  ring V min {min(v):6.1f}  median {np.median(v):6.1f}  max {max(v):6.1f}')


if __name__ == '__main__':
    main()
