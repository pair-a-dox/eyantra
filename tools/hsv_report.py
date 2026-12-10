#!/usr/bin/env python3
'''
Prints the HSV spread of pixels you point at, so the colour ranges come from data.

  python3 tools/hsv_report.py frames/0000_color.png \
      --box azurite 210 300 250 330 --box azurite 400 310 440 340 \
      --box malachite ... --bg 50 50 150 150

Each --box is  kind x0 y0 x1 y1  (pixels, inside the coloured face of an ore).
Each --bg  is  x0 y0 x1 y1       (pixels of table, tape, cables: things that must NOT match).
OpenCV HSV: H 0-179, S 0-255, V 0-255. The suggested range is only a starting point:
look at the numbers, at the overlap line, and at the mask in replay_check before using it.
'''

import argparse

import cv2
import numpy as np


def crop(hsv, b):
    x0, y0, x1, y1 = (int(v) for v in b)
    return hsv[y0:y1, x0:x1].reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image')
    ap.add_argument('--box', nargs=5, action='append', default=[], metavar=('KIND', 'X0', 'Y0', 'X1', 'Y1'))
    ap.add_argument('--bg', nargs=4, action='append', default=[], metavar=('X0', 'Y0', 'X1', 'Y1'))
    ap.add_argument('--margin', type=int, default=5, help='added around the 2nd..98th percentile')
    a = ap.parse_args()
    hsv = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2HSV)
    bg = np.concatenate([crop(hsv, b) for b in a.bg]) if a.bg else np.zeros((0, 3), np.uint8)

    kinds = {}
    for k, *b in a.box:
        kinds.setdefault(k, []).append(crop(hsv, b))
    for k, parts in kinds.items():
        px = np.concatenate(parts).astype(int)
        print(f'\n{k}: {len(px)} pixels from {len(parts)} box(es)')
        for i, name in enumerate('HSV'):
            pc = np.percentile(px[:, i], [0, 2, 50, 98, 100])
            print(f'  {name}: min {pc[0]:.0f}  p2 {pc[1]:.0f}  median {pc[2]:.0f}  p98 {pc[3]:.0f}  max {pc[4]:.0f}')
        lo = [max(0, int(np.percentile(px[:, i], 2)) - a.margin) for i in range(3)]
        hi = [min(179 if i == 0 else 255, int(np.percentile(px[:, i], 98)) + a.margin) for i in range(3)]
        print(f'  suggested range (starting point): {lo + hi}')
        if len(bg):
            inside = np.all((bg >= lo) & (bg <= hi), axis=1).mean()
            print(f'  share of background pixels inside that range: {inside * 100:.1f} %  (want ~0)')
        whole = np.all((hsv.reshape(-1, 3) >= lo) & (hsv.reshape(-1, 3) <= hi), axis=1).mean()
        print(f'  share of the whole image inside that range: {whole * 100:.2f} %')


if __name__ == '__main__':
    main()
