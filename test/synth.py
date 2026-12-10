'''
Synthetic scene for testing core.py without ROS or a camera.

It is a CHECK OF THE GEOMETRY ONLY (pixel + depth -> base_link, IDs, gates). It says nothing
about real colours or real depth noise: those are tuned on the Slot 1 recording.
'''

import math

import cv2
import numpy as np

W, H = 640, 480
FX = FY = 600.0
CX, CY = 320.0, 240.0
K = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]

# Camera 1.0 m behind and 1.0 m above the origin, looking forward and pitched 45 degrees down.
PITCH = math.radians(45.0)
FWD = np.array([math.cos(PITCH), 0.0, -math.sin(PITCH)])
RIGHT = np.array([0.0, -1.0, 0.0])
DOWN = np.cross(FWD, RIGHT)
R = np.stack([RIGHT, DOWN, FWD], axis=1)         # columns: camera x, y, z in base_link
T = np.array([-1.0, 0.0, 1.0])

TABLE_Z = -0.0762                                 # ore tops are at z = 0
FACE = 0.1016

BGR = {'azurite': (200, 60, 20), 'malachite': (40, 200, 40), 'vanadinite': (20, 120, 230)}


def project(p):
    '''base_link point -> pixel (u, v)'''
    c = R.T @ (np.asarray(p, float) - T)
    return FX * c[0] / c[2] + CX, FY * c[1] / c[2] + CY


def _poly(img, centre, half, z, colour):
    cx, cy = centre
    corners = [(cx + sx * half, cy + sy * half, z) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pts = np.array([project(c) for c in corners], np.int32)
    cv2.fillConvexPoly(img, pts, colour)


def render(ores, extras=(), rng=None, depth_noise=0.003):
    '''
    ores:   list of (kind, x, y) with the top face at z = 0
    extras: list of (kind, x, y, half) flat coloured patches on the table (tape, false blobs)
    Returns (bgr uint8, depth float32 in metres).
    '''
    rng = rng or np.random.default_rng(0)
    img = np.full((H, W, 3), (150, 150, 150), np.uint8)
    for kind, x, y, half in extras:
        _poly(img, (x, y), half, TABLE_Z, BGR[kind])
    for kind, x, y in ores:
        _poly(img, (x, y), FACE / 2 + 0.02, 0.0, (10, 10, 10))      # black body seen from above
        _poly(img, (x, y), FACE / 2, 0.0, BGR[kind])                # coloured top face

    # Depth: intersect every pixel ray with the table plane, or the top plane over an ore.
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    ray = np.stack([(us - CX) / FX, (vs - CY) / FY, np.ones_like(us, float)], axis=-1)
    d_base = ray @ R.T
    depth = ((TABLE_Z - T[2]) / d_base[..., 2]).astype(np.float32)
    top = np.zeros((H, W), np.uint8)
    for kind, x, y in ores:
        _poly(top, (x, y), FACE / 2 + 0.02, 0.0, 255)
    depth_top = ((0.0 - T[2]) / d_base[..., 2]).astype(np.float32)
    depth = np.where(top > 0, depth_top, depth)
    depth += rng.normal(0, depth_noise, depth.shape).astype(np.float32)
    return img, depth
