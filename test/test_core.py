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
