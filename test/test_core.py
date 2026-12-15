import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

import synth                                            # noqa: E402
from sc_task4a import core                              # noqa: E402

ORES = [('azurite', 0.20, -0.25), ('azurite', 0.20, 0.25),
        ('malachite', 0.45, -0.25), ('malachite', 0.45, 0.25),
        ('vanadinite', 0.70, -0.25), ('vanadinite', 0.70, 0.25)]


def run_frame(params, ores, extras=(), seed=0):
    img, depth = synth.render(ores, extras, np.random.default_rng(seed))
    stats = {}
    dets = []
    for c in core.detect(img, params, stats):
        p = core.face_point(c.mask, depth, synth.K, synth.R, synth.T, params, stats)
        if p is not None:
            dets.append((c.kind, p))
    return dets, stats


def test_positions_within_5mm():
    params = core.Params()
    dets, _ = run_frame(params, ORES)
    assert len(dets) == 6
    for kind, x, y in ORES:
        near = min((np.hypot(p[0] - x, p[1] - y) for k, p in dets if k == kind))
        assert near < 0.005, (kind, x, y, near)
    for _, p in dets:
        assert abs(p[2]) < 0.005                         # top face height


def test_false_blobs_rejected():
    params = core.Params()
    extras = [('azurite', 0.30, 0.0, 0.01),               # tiny blue tape: too small
              ('malachite', 0.60, 0.0, 0.35)]             # big green mat: too big in 3D
    dets, stats = run_frame(params, ORES, extras)
    assert len(dets) == 6, stats


def test_ids_named_and_locked():
    params = core.Params()
    tr = core.Tracker(params)
    for seed in range(40):
        dets, _ = run_frame(params, ORES, seed=seed)
        tr.update(dets)
    names = tr.named()
    assert sorted(names) == sorted(
        [f'{k}_ore_{n}' for k in core.KINDS for n in (1, 2)])
    for kind in core.KINDS:
        assert names[f'{kind}_ore_1'][1] < names[f'{kind}_ore_2'][1]   # smaller y is _1
    assert all(t.n for tl in tr.tracks.values() for t in tl)           # locked


def test_name_survives_one_ore_hidden_then_back():
    params = core.Params()
    tr = core.Tracker(params)
    for seed in range(40):
        dets, _ = run_frame(params, ORES, seed=seed)
        tr.update(dets)
    before = tr.named()
    hidden = [o for o in ORES if not (o[0] == 'azurite' and o[2] < 0)]
    for seed in range(40, 70):
        dets, _ = run_frame(params, hidden, seed=seed)
        tr.update(dets)
    after = tr.named()
    assert after['azurite_ore_1'] == before['azurite_ore_1'] or \
        np.allclose(after['azurite_ore_1'], before['azurite_ore_1'], atol=0.003)


def test_flickering_blob_does_not_replace_a_real_ore():
    params = core.Params()
    tr = core.Tracker(params)
    for seed in range(60):
        ores = list(ORES)
        extras = [('azurite', 0.30, 0.0, 0.05)] if seed % 7 == 0 else []
        dets, _ = run_frame(params, ores, extras, seed=seed)
        tr.update(dets)
    names = tr.named()
    assert abs(names['azurite_ore_1'][1] + 0.25) < 0.01
    assert abs(names['azurite_ore_2'][1] - 0.25) < 0.01


def test_depth_encodings():
    mm = np.array([[0, 1000, 1500]], np.uint16)
    m = core.depth_to_metres(mm, '16UC1')
    assert np.isnan(m[0, 0]) and abs(m[0, 1] - 1.0) < 1e-6 and abs(m[0, 2] - 1.5) < 1e-6
    f = core.depth_to_metres(np.array([[np.nan, 2.0]], np.float32), '32FC1')
    assert np.isnan(f[0, 0]) and f[0, 1] == 2.0


# ---------------------------------------------------------------------------------------
# A real frame from our own simulator (Task 3 world, 4 ores, orange rocks and a magenta
# marker around). The camera pose is the approximate sim mount (x -1.152, y -0.020,
# z 1.238, pitched 48 degrees down); all four ore tops come out at the same height
# (about -0.068 m), which is the evidence that it is close enough for this test.
# ---------------------------------------------------------------------------------------

import math  # noqa: E402

import cv2  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), 'data')


def sim_frame_detections(**overrides):
    K = [457.65, 0, 320, 0, 457.65, 240, 0, 0, 1]
    pitch = math.radians(48)
    fwd = np.array([math.cos(pitch), 0, -math.sin(pitch)])
    right = np.array([0, -1.0, 0])
    R = np.stack([right, np.cross(fwd, right), fwd], axis=1)
    T = np.array([-1.152, -0.020, 1.238])
    img = cv2.imread(os.path.join(DATA, 'sim3b_color.png'))
    depth = np.load(os.path.join(DATA, 'sim3b_depth.npy'))
    p = core.Params()
    for k, v in overrides.items():
        setattr(p, k, v)
    out = []
    for c in core.detect(img, p):
        q = core.face_point(c.mask, depth, K, R, T, p)
        if q is not None:
            out.append((c.kind, q))
    return out


def test_real_sim_frame_with_sim_settings():
    dets = sim_frame_detections(z_min=-0.12, z_max=0.02)
    kinds = sorted(k for k, _ in dets)
    assert kinds == ['azurite', 'azurite', 'malachite', 'vanadinite'], kinds
    assert all(abs(q[2] + 0.068) < 0.01 for _, q in dets)


def test_ring_limit_60_would_lose_a_real_ore():
    # The reason ring_v_max defaults to 100: one real blue ore has a ring brightness of 64.
    dets = sim_frame_detections(ring_v_max=60.0, z_min=-0.12, z_max=0.02)
    assert sorted(k for k, _ in dets).count('azurite') == 1


def test_height_rule_drops_static_blobs_at_another_height():
    # Static false blobs are seen as often as real ores, so counting hits cannot reject them.
    params = core.Params()
    params.use_ring = False
    params.height_tol = 0.03
    ores = [o for o in ORES if o[0] == 'malachite'] + [o for o in ORES if o[0] != 'malachite']
    extras = [('malachite', 0.30, -0.45, 0.05), ('malachite', 0.30, 0.45, 0.05)]   # on the table, 7.6 cm lower
    tr = core.Tracker(params)
    for seed in range(40):
        dets, _ = run_frame(params, ores, extras, seed=seed)
        tr.update(dets)
    names = tr.named()
    assert abs(names['malachite_ore_1'][2]) < 0.01 and abs(names['malachite_ore_2'][2]) < 0.01
    assert abs(names['malachite_ore_1'][0] - 0.45) < 0.01
    params.height_tol = 0.0
    tr2 = core.Tracker(params)
    for seed in range(40):
        dets, _ = run_frame(params, ores, extras, seed=seed)
        tr2.update(dets)
    # without the rule the choice between equally-seen blobs is not reliable (documents the risk)
    zs = [v[2] for k, v in tr2.named().items() if k.startswith('malachite')]
    assert len(zs) == 2


def test_static_false_blob_far_below_the_ores_cannot_displace_a_real_ore():
    # The case seen in the replay on our simulator bag: a static orange blob 0.49 m below the ore
    # tops was seen in every frame, as often as a real ore, and took the place of vanadinite_ore_2.
    params = core.Params()                                   # height_tol is on by default
    real = [('azurite', (-0.003, -0.783, -0.064)), ('azurite', (-0.003, -0.644, -0.064)),
            ('malachite', (-0.142, -0.783, -0.064)), ('malachite', (-0.142, -0.643, -0.064)),
            ('vanadinite', (-0.281, -0.783, -0.064)), ('vanadinite', (-0.281, -0.644, -0.064))]
    false = ('vanadinite', (-0.401, -0.566, -0.550))
    tr = core.Tracker(params)
    for _ in range(31):
        tr.update([false] + real)          # the false blob is detected first, as in the replay
    names = tr.named()
    assert len(names) == 6
    assert abs(names['vanadinite_ore_2'][1] + 0.644) < 0.005 and abs(names['vanadinite_ore_2'][2] + 0.064) < 0.005
    params.height_tol = 0.0                                  # documents the failure without the rule
    tr2 = core.Tracker(params)
    for _ in range(31):
        tr2.update([false] + real)         # equal hits: the tie goes to whichever was detected first
    assert abs(tr2.named()['vanadinite_ore_2'][2] + 0.064) > 0.1


def test_z_offset_moves_only_the_published_height():
    params = core.Params()
    params.z_offset = -0.0381
    tr = core.Tracker(params)
    for _ in range(10):
        tr.update([('azurite', (0.1, 0.2, -0.064))])
    x, y, z = tr.named()['azurite_ore_1']
    assert (x, y) == (0.1, 0.2) and abs(z - (-0.064 - 0.0381)) < 1e-9


def test_duplicate_track_on_one_ore_cannot_replace_the_other_ore():
    # Seen on the real camera: a second track 2 cm from malachite_ore_2 took the place of malachite_ore_1.
    params = core.Params()
    tr = core.Tracker(params)
    ore1, ore2, dup = (0.176, 0.470, 0.158), (0.477, 0.738, 0.164), (0.465, 0.754, 0.146)
    for _ in range(40):
        tr.update([('malachite', ore1), ('malachite', ore2)])
    for _ in range(100):                      # only ore 2 is seen from now on
        tr.update([('malachite', ore2)])
    d = core.Track('malachite', params.window)
    for _ in range(150):                      # a duplicate track on ore 2 with more detections than ore 1
        d.add(dup)
    tr.tracks['malachite'].append(d)
    names = tr.named()
    assert abs(names['malachite_ore_1'][0] - ore1[0]) < 0.01 and abs(names['malachite_ore_1'][1] - ore1[1]) < 0.01, names
    assert abs(names['malachite_ore_2'][0] - ore2[0]) < 0.02, names


# ---- flat ore-top plane (v10) ------------------------------------------------------------
# Real-camera numbers from Slot 1: camera at (1.254, -0.070, 1.233), ore tops about 0.164 m high,
# depth on one face wobbles by several cm along the viewing ray.

CAM = np.array([1.254, -0.070, 1.233])
TRUE6 = [('azurite', (0.019, 0.548)), ('azurite', (0.274, 0.610)),
         ('malachite', (0.182, 0.468)), ('malachite', (0.478, 0.741)),
         ('vanadinite', (0.414, 0.416)), ('vanadinite', (0.128, 0.733))]
TOP = 0.164


def noisy_dets(rng, spread):
    '''One frame: each ore seen at a random distance along its own viewing ray (depth noise).'''
    out = []
    for kind, (x, y) in TRUE6:
        p = np.array([x, y, TOP])
        s = 1.0 + rng.uniform(-spread, spread)
        out.append((kind, tuple(CAM + (p - CAM) * s)))
    return out


def test_flatten_gives_exact_positions_from_ray_noise():
    rng = np.random.default_rng(3)
    tr = core.Tracker(core.Params())
    tr.cam = CAM
    for _ in range(200):
        tr.update(noisy_dets(rng, 0.05))               # +-5 % along the ray, about +-8 cm
    names = tr.named()
    assert len(names) == 6, names
    truth = {}
    for k in core.KINDS:                               # _1 is the ore with the smaller y
        for n, xy in enumerate(sorted((xy for kk, xy in TRUE6 if kk == k), key=lambda a: a[1]), 1):
            truth[f'{k}_ore_{n}'] = xy
    for n, (x, y) in truth.items():
        assert np.hypot(names[n][0] - x, names[n][1] - y) < 0.004, (n, names[n], x, y)
        assert abs(names[n][2] - TOP) < 0.012, (n, names[n])
    assert all(sum(1 for t in tl if t.hits >= 5) == 2 for tl in tr.tracks.values())   # no split tracks


def test_without_flatten_the_same_noise_splits_tracks():
    rng = np.random.default_rng(3)
    p = core.Params()
    p.flatten = False
    tr = core.Tracker(p)
    tr.cam = CAM
    for _ in range(200):
        tr.update(noisy_dets(rng, 0.05))
    assert any(len(tl) > 2 for tl in tr.tracks.values())     # shows what the plane step fixes


def test_nothing_is_tracked_until_the_plane_height_is_known():
    rng = np.random.default_rng(0)
    tr = core.Tracker(core.Params())
    tr.cam = CAM
    for _ in range(3):                                  # 18 heights < flat_min 30
        tr.update(noisy_dets(rng, 0.01))
    assert tr.named() == {} and tr.plane_z() is None
    for _ in range(10):
        tr.update(noisy_dets(rng, 0.01))
    assert len(tr.named()) == 6 and abs(tr.plane_z() - TOP) < 0.01


def test_detection_far_from_the_plane_is_not_an_ore_top():
    rng = np.random.default_rng(0)
    tr = core.Tracker(core.Params())
    tr.cam = CAM
    for _ in range(40):
        tr.update(noisy_dets(rng, 0.01) + [('azurite', (0.30, 0.50, 0.30))])   # glare at 30 cm
    names = tr.named()
    assert len(names) == 6, names
    assert all(abs(p[2] - TOP) < 0.01 for p in names.values())
    assert sum(len(tl) for tl in tr.tracks.values()) == 6


def test_flatten_moves_a_point_only_along_its_viewing_ray():
    tr = core.Tracker(core.Params())
    tr.cam = CAM
    p = np.array([0.30, 0.55, 0.20])
    q = np.array(tr._flatten(tuple(p), 0.164))
    assert abs(q[2] - 0.164) < 1e-9
    assert np.linalg.norm(np.cross(p - CAM, q - CAM)) < 1e-9      # same line through the camera


# ---- real camera data (Slot 1, 10 Dec 2026) -----------------------------------------------
# Three frames of the real arena (right part of the 1280x720 image: the six cubes and the blue
# cap of the robot arm), stored as crops. Depth is stored in float16 (0.5 mm steps at 1.5 m).

def real_frame(k):
    z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'real_slot1_crops.npz'))
    u0, v0 = (int(a) for a in z['origin_uv'])
    w, h = (int(a) for a in z['size_wh'])
    rgb = np.zeros((h, w, 3), np.uint8)
    depth = np.full((h, w), np.nan, np.float32)
    crop = z['color_rgb'][k]
    rgb[v0:v0 + crop.shape[0], u0:u0 + crop.shape[1]] = crop
    depth[v0:v0 + crop.shape[0], u0:u0 + crop.shape[1]] = z['depth'][k].astype(np.float32)
    return rgb[:, :, ::-1].copy(), depth


REAL_K = [915.3003540039062, 0, 642.724365234375, 0, 914.0320434570312, 361.9780578613281, 0, 0, 1]
REAL_Q = np.array([0.656, 0.654, -0.266, -0.267])
REAL_T = np.array([1.254, -0.070, 1.233])


def real_params():
    import yaml
    raw = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'ore_perception.yaml'))
                         )['ore_perception_node']['ros__parameters']
    p = core.Params()
    for kind in core.KINDS:
        f = raw[f'hsv_{kind}']
        p.hsv[kind] = [(tuple(f[i:i + 3]), tuple(f[i + 3:i + 6])) for i in range(0, len(f), 6)]
    for k, v in raw.items():
        if hasattr(p, k) and k != 'hsv':
            setattr(p, k, type(getattr(p, k))(v))
    return p


def test_real_frames_give_the_six_ores_and_reject_the_arm_cap():
    p = real_params()
    R = core.quat_to_matrix(REAL_Q / np.linalg.norm(REAL_Q))
    want = {'azurite': [(0.02, 0.55), (0.27, 0.61)], 'malachite': [(0.17, 0.47), (0.47, 0.745)],
            'vanadinite': [(0.415, 0.415), (0.13, 0.73)]}
    for k in range(3):
        bgr, depth = real_frame(k)
        stats = {}
        dets = []
        for c in core.detect(bgr, p, stats):
            xyz = core.face_point(c.mask, depth, REAL_K, R, REAL_T, p, stats)
            if xyz is not None:
                dets.append((c.kind, xyz))
        assert len(dets) == 6, (k, dets, stats)             # the blue arm cap fails the ring check
        for kind, pts in want.items():
            for x, y in pts:
                d = min(np.hypot(q[0] - x, q[1] - y) for kk, q in dets if kk == kind)
                assert d < 0.04, (k, kind, x, y, d)
        assert all(0.12 < q[2] < 0.21 for _, q in dets)     # tops are at about 0.165 m


def test_hull_area_gate_rejects_a_face_that_is_too_small_or_too_big():
    p = core.Params()
    dets, _ = run_frame(p, ORES)
    assert len(dets) == 6                                  # off by default
    p.hull_min, p.hull_max = 0.05, 0.09                    # a face of this synthetic scene is far smaller
    dets, stats = run_frame(p, ORES)
    assert dets == [] and stats.get('hull') == 6, (dets, stats)
    p.hull_min, p.hull_max = 0.0, 0.0001
    dets, stats = run_frame(p, ORES)
    assert dets == [] and stats.get('hull') == 6, (dets, stats)
