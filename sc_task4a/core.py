#!/usr/bin/env python3
'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  Task 4A (real camera, Remote Labs): the ROS-free part of the ore perception.
*  Everything that needs a decision about the image, the depth or the ore identities
*  lives here, so it can be tested on recorded frames without ROS.
*
*****************************************************************************************
'''

# Team ID:          2199
# Author List:      Team 2199
# Filename:         core.py
# Functions:        quat_to_matrix, backproject, depth_to_metres, detect, face_point
# Classes:          Params, Candidate, Track, Tracker

################### IMPORT MODULES #######################

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


##################### PARAMETERS #######################
#
# Every number that depends on the scene (colour, light, camera height, resolution) is a
# parameter, so it can be changed in config/ore_perception.yaml without editing code.
# The defaults below are the SIMULATION values from Stage 1 and are only placeholders:
# they are replaced after we look at real frames (see README, "Tuning order").

KINDS = ('azurite', 'malachite', 'vanadinite')

# OpenCV HSV: H is 0-179, S and V are 0-255. One kind may have several (low, high) ranges.
SIM_HSV = {
    'azurite':    [((100, 120, 50), (130, 255, 255))],
    'malachite':  [((40, 100, 50), (85, 255, 255))],
    'vanadinite': [((5, 120, 80), (22, 255, 255))],
}


@dataclass
class Params:
    '''
    Description:    All tunable numbers of the perception, with the Stage 1 values as defaults.
    '''

    hsv: dict = field(default_factory=lambda: {k: list(v) for k, v in SIM_HSV.items()})

    # 2D gates. Areas are in pixels of a 640-wide image and are scaled by (width / 640)^2,
    # so a different real image size does not silently change them.
    ref_width: int = 640
    min_area: float = 40.0
    max_area: float = 12000.0
    open_px: int = 3               # opening kernel, removes speckle
    ring_px: int = 11              # width of the ring looked at around a face
    ring_v_max: float = 100.0      # the ore body is black: mean V of the ring must be below this
                                   # (Task 1A used 100; a real sim ore read 64, so 60 was too tight)
    use_ring: bool = True

    # Depth.
    min_depth: float = 0.1         # m
    max_depth: float = 5.0         # m
    erode_px: int = 5              # shrink the face mask: depth is worst at the edges
    min_depth_px: int = 15         # valid depth pixels needed on a face
    top_z_tol: float = 0.02        # m, pixels this close to the median height form the flat top

    # 3D gates in base_link. Wide by default, tighten them after the Slot 1 recording.
    size_min: float = 0.04         # m, extent of a face (real face is 0.1016 m)
    size_max: float = 0.14
    hull_min: float = 0.0          # m^2, area of the flat top as the convex hull of its points in (x, y).
    hull_max: float = 0.0          # 0 = off. It is measured on the ERODED face, so it depends on erode_px:
                                   # real faces at 1280 px with erode_px 5 give 0.002-0.006 m^2.
    z_min: float = -0.60
    z_max: float = 0.60
    x_min: float = -3.0
    x_max: float = 3.0
    y_min: float = -3.0
    y_max: float = 3.0

    # Identity tracking.
    match_dist: float = 0.04       # m, a detection this close (x, y) to a track is the same ore
    window: int = 25               # samples of a track used for its median position
    min_hits: int = 5              # detections before a track is published
    lock_hits: int = 30            # detections of both ores of a kind before 1 / 2 is fixed
    max_per_kind: int = 2          # two ores of each kind
    max_tracks_per_kind: int = 10  # bound on remembered false blobs

    # Added to z of every published ore (m). The camera measures the TOP face. The 4A page says the
    # ore's top face; the official Task 1A starter file says "the ore is named by its middle", which
    # would be z_offset = -0.0381 (half of the 76.2 mm ore height). OPEN QUESTION for e-Yantra.
    z_offset: float = 0.0
    min_sep: float = 0.05            # two ores of one colour are never closer than this (m); closer tracks are the same ore
    height_tol: float = 0.03       # m. All ore tops must be within this of the median top height of
                                   # the confirmed tracks: the six ores stand on one flat surface.
                                   # A static false blob at another height is dropped. Needs >= 4
                                   # confirmed tracks. Set 0 to turn off if Slot 1 shows ores at
                                   # different heights.

    # Flat ore-top plane (added after the Slot 1 recording). On the real camera the depth on a
    # cube top is not flat: it ripples by about +-3 cm and the ripple changes every frame, so
    # one face's depth is a poor measurement. The colour centre of a face is very exact
    # (0.5 px), and all six tops are at one height. So: the height of the plane is the median
    # of every face height seen so far (hundreds of samples), and each detection is moved
    # ALONG ITS OWN VIEWING RAY to that plane. The direction comes from the image, the height
    # from the pool. Needs the camera position (the node sets Tracker.cam); without it nothing
    # changes. Set flatten false if ores can stand at different heights.
    flatten: bool = True
    flat_pool: int = 600           # face heights kept for the median
    flat_min: int = 30             # heights needed before the plane is trusted (no tracking before)
    flat_tol: float = 0.06         # m, a detection this far from the plane height is not an ore top


@dataclass
class Candidate:
    '''
    Description:    One coloured blob seen in the colour image.
    '''

    kind: str
    u: int
    v: int
    mask: np.ndarray
    ring_v: float


##################### HELPER FUNCTIONS #######################

def quat_to_matrix(q):
    '''
    Description:    Rotation matrix of a quaternion (x, y, z, w).
    '''

    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def backproject(us, vs, zs, K, R, t):
    '''
    Description:    Pixels with depth to points in base_link.

    Args:
        us, vs, zs (ndarray):  Pixel columns, rows and z-depth in metres
        K          (list):     Camera intrinsics, row-major 3x3 (fx at 0, cx at 2, fy at 4, cy at 5)
        R, t       :           Rotation (3x3) and translation (3) of camera -> base_link

    Returns:
        (N, 3) ndarray of points in base_link
    '''

    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    pts = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
    return pts @ R.T + t


def depth_to_metres(arr, encoding):
    '''
    Description:    Depth image in metres, whatever the camera sends.
                    16UC1 is millimetres (RealSense default), 32FC1 is metres.
                    Zero, NaN and Inf mean "no reading" and become NaN.
    '''

    d = np.asarray(arr).astype(np.float32)
    if encoding == '16UC1':
        d = d / 1000.0
    elif encoding != '32FC1':
        raise ValueError(f'unsupported depth encoding {encoding!r}')
    d[~np.isfinite(d) | (d <= 0.0)] = np.nan
    return d


def _odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1


def detect(bgr, params, stats=None, trace=None):
    '''
    Description:    Finds the coloured faces in a BGR image.

    Args:
        bgr    (ndarray): colour image
        params (Params):  thresholds
        stats  (dict):    optional, counts why blobs were thrown out (for the tuning notes)
        trace  (list):    optional, receives (kind, u, v, area, ring_v, passed_ring) of every blob
                          that reaches the ring check, for choosing ring_v_max

    Returns:
        List of Candidate
    '''

    def count(key):
        if stats is not None:
            stats[key] = stats.get(key, 0) + 1

    h, w = bgr.shape[:2]
    s = w / float(params.ref_width)
    min_area, max_area = params.min_area * s * s, params.max_area * s * s
    open_k = np.ones((_odd(params.open_px * s),) * 2, np.uint8)
    ring_k = np.ones((_odd(params.ring_px * s),) * 2, np.uint8)
    inner_k = np.ones((_odd(3 * s),) * 2, np.uint8)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2]
    found = []
    for kind, ranges in params.hsv.items():
        m = np.zeros((h, w), np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, open_k)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                count('area')
                continue
            mom = cv2.moments(c)
            if mom['m00'] == 0:
                continue
            u, v = int(mom['m10'] / mom['m00']), int(mom['m01'] / mom['m00'])
            blob = np.zeros((h, w), np.uint8)
            cv2.drawContours(blob, [c], -1, 255, -1)
            # Ring around the face: the ore body is black, so the ring must be dark.
            ring = cv2.bitwise_and(cv2.dilate(blob, ring_k), cv2.bitwise_not(cv2.dilate(blob, inner_k)))
            px = val[ring > 0]
            ring_v = float(px.mean()) if px.size else 255.0
            passed = ring_v <= params.ring_v_max
            if trace is not None:
                trace.append((kind, u, v, area, ring_v, passed))
            if params.use_ring and not passed:
                count('ring')
                continue
            found.append(Candidate(kind, u, v, blob, ring_v))
    return found


def face_point(mask, depth, K, R, t, params, stats=None):
    '''
    Description:    Centre of a coloured face in base_link, from every depth pixel on it.

    Args:
        mask  (ndarray): face as a uint8 image
        depth (ndarray): depth in metres, NaN where there is no reading, same size as mask

    Returns:
        (x, y, z) in base_link, or None when the face fails a check
    '''

    def reject(key):
        if stats is not None:
            stats[key] = stats.get(key, 0) + 1
        return None

    s = mask.shape[1] / float(params.ref_width)
    k = np.ones((_odd(params.erode_px * s),) * 2, np.uint8)
    inner = cv2.erode(mask, k)
    if np.count_nonzero(inner) < params.min_depth_px:
        inner = mask                        # a small face: keep all of it
    vs, us = np.nonzero(inner)
    zs = depth[vs, us]
    ok = np.isfinite(zs) & (zs > params.min_depth) & (zs < params.max_depth)
    if ok.sum() < params.min_depth_px:
        return reject('depth_few')
    us, vs, zs = us[ok].astype(float), vs[ok].astype(float), zs[ok].astype(float)
    pts = backproject(us, vs, zs, K, R, t)

    # The top is flat: keep the pixels that sit at the median height, drop the rest.
    zmed = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - zmed) < params.top_z_tol]
    if len(pts) < params.min_depth_px:
        return reject('flat_few')
    if not (params.z_min < zmed < params.z_max):
        return reject('z_band')
    extent = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    if not (params.size_min < extent < params.size_max):
        return reject('size')
    if params.hull_max > 0:
        hull_area = cv2.contourArea(cv2.convexHull((pts[:, :2] * 1000.0).astype(np.float32))) / 1e6
        if not (params.hull_min <= hull_area <= params.hull_max):
            return reject('hull')
    x, y = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    if not (params.x_min < x < params.x_max and params.y_min < y < params.y_max):
        return reject('bounds')
    return (x, y, float(np.median(pts[:, 2])))


##################### IDENTITY TRACKING #######################

class Track:
    '''
    Description:    One ore as seen over many frames. Its position is the median of the last
                    `window` measurements, so single bad frames do not move it.
    '''

    def __init__(self, kind, window):
        self.kind = kind
        self.samples = deque(maxlen=window)
        self.hits = 0
        self.n = None              # 1 or 2 once fixed

    def add(self, xyz):
        self.samples.append(xyz)
        self.hits += 1

    @property
    def pos(self):
        return np.median(np.array(self.samples), axis=0)


class Tracker:
    '''
    Description:    Keeps the same ore under the same name for the whole run.

    Rules (every one of them is something to explain in the viva):
      1. A detection joins the nearest track of its colour if that track is closer than
         match_dist in (x, y); otherwise it starts a new track.
      2. A track is shown only after min_hits detections (a flicker is not an ore).
      3. Of the tracks of one colour, the two with the most detections are the ores. Real
         ores are seen in every frame; false blobs (tape, glare) come and go. A STATIC false
         blob is seen as often as a real ore, so it is removed by the colour, ring, size and
         height gates (and optionally height_tol), not by counting.
      4. The two ores of a colour are named _1 and _2 by their y in base_link, smaller y
         first, ties by x. Once both have lock_hits detections the names are fixed for good.
    '''

    def __init__(self, params):
        self.p = params
        self.tracks = {k: [] for k in params.hsv}
        self.cam = None                          # camera position in base_link; set by the node
        self.zpool = deque(maxlen=params.flat_pool)

    def plane_z(self):
        '''Height of the common ore-top plane (median of all face heights seen), or None while unknown.'''
        if len(self.zpool) < self.p.flat_min:
            return None
        return float(np.median(self.zpool))

    def _flatten(self, xyz, z0):
        '''
        Moves a measured face point along the line camera -> point until it is at height z0.
        Returns None for a point that is not near the plane or is not below the camera.
        '''
        if abs(xyz[2] - z0) > self.p.flat_tol:
            return None
        cx, cy, cz = self.cam
        den = xyz[2] - cz
        if den >= -1e-6:
            return None
        k = (z0 - cz) / den
        return (cx + (xyz[0] - cx) * k, cy + (xyz[1] - cy) * k, z0)

    def _out(self, t):
        x, y, z = (float(v) for v in t.pos)
        return (x, y, z + self.p.z_offset)

    def update(self, dets):
        '''
        Args:
            dets: list of (kind, (x, y, z)) from one frame
        '''

        p = self.p
        if p.flatten and self.cam is not None:
            self.zpool.extend(xyz[2] for _, xyz in dets)
            z0 = self.plane_z()
            if z0 is None:
                return                              # plane height not known yet: nothing is tracked
            flat = [(kind, self._flatten(xyz, z0)) for kind, xyz in dets]
            dets = [(kind, f) for kind, f in flat if f is not None]
        for kind, xyz in dets:
            tl = self.tracks[kind]
            best, best_d = None, p.match_dist
            for t in tl:
                q = t.pos
                d = math.hypot(q[0] - xyz[0], q[1] - xyz[1])
                if d < best_d:
                    best, best_d = t, d
            if best is None:
                best = Track(kind, p.window)
                tl.append(best)
            best.add(xyz)
            if len(tl) > p.max_tracks_per_kind:
                tl.sort(key=lambda t: -t.hits)
                del tl[p.max_tracks_per_kind:]

    def summary(self):
        '''One line per confirmed track (for the log): kind, position, detections, fixed number.'''
        rows = []
        for kind, tl in self.tracks.items():
            for t in sorted(tl, key=lambda t: -t.hits):
                if t.hits >= self.p.min_hits:
                    x, y, z = (float(v) for v in t.pos)
                    rows.append(f'{kind[:3]} ({x:.3f},{y:.3f},{z:.3f}) hits={t.hits} n={t.n}')
        return rows

    def named(self):
        '''
        Returns:
            dict name -> (x, y, z) for every ore that is confirmed right now
        '''

        p = self.p
        out = {}
        # Optional: ore tops share one height, a static false blob (rock, tape) at another height is dropped.
        confirmed = [t for tl in self.tracks.values() for t in tl if t.hits >= p.min_hits]
        zref = None
        if p.height_tol > 0 and len(confirmed) >= 4:
            zref = float(np.median([t.pos[2] for t in confirmed]))
        for kind, tl in self.tracks.items():
            ok = [t for t in tl if t.hits >= p.min_hits and (zref is None or abs(t.pos[2] - zref) <= p.height_tol)]
            top = []
            for t in sorted(ok, key=lambda t: -t.hits):      # most-seen first
                if all(math.hypot(t.pos[0] - u.pos[0], t.pos[1] - u.pos[1]) >= p.min_sep for u in top):
                    top.append(t)                               # a track on top of a better one is the same ore
                if len(top) == p.max_per_kind:
                    break
            if not top:
                continue
            if len(top) == 1:
                t = top[0]
                out[f'{kind}_ore_{t.n or 1}'] = self._out(t)
                continue
            a, b = top
            if a.n and b.n and a.n != b.n:
                num = {id(a): a.n, id(b): b.n}
            elif (a.n is None) != (b.n is None):
                # One name is already fixed: the other ore takes the number that is left.
                fixed, free = (a, b) if a.n else (b, a)
                num = {id(fixed): fixed.n, id(free): 3 - fixed.n}
            else:
                ordered = sorted(top, key=lambda t: (round(float(t.pos[1]), 3), float(t.pos[0])))
                num = {id(t): i + 1 for i, t in enumerate(ordered)}
                if min(a.hits, b.hits) >= p.lock_hits:
                    for t in top:
                        t.n = num[id(t)]
            for t in top:
                out[f'{kind}_ore_{num[id(t)]}'] = self._out(t)
        return out
