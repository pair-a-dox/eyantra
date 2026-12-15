'''
Smoke test of ore_perception_4a.py with a stand-in for ROS (ROS is not installed on the
machine where this was written). It checks the wiring: parameters, colour/depth pairing,
tracker, TF output. It does NOT replace a run in the lab or in the simulator.
'''
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402


class Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def build_fake_ros():
    sent, logs = [], []

    class Logger:
        def info(self, m, **k): logs.append(('info', m))
        def warn(self, m, **k): logs.append(('warn', m))

    class Param:
        def __init__(self, v): self.value = v

    class Node:
        def __init__(self, name, **k):
            self.overrides = {}
        def declare_parameter(self, name, default, desc=None):
            return Param(self.overrides.get(name, default))
        def get_logger(self): return Logger()
        def create_subscription(self, *a, **k): return None
        def create_timer(self, *a, **k): return None
        def create_publisher(self, *a, **k): return types.SimpleNamespace(publish=lambda m: None)
        def get_clock(self):
            return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: Msg(sec=1, nanosec=0)))

    class Bridge:
        def imgmsg_to_cv2(self, m, enc): return m.data
        def cv2_to_imgmsg(self, a, enc): return Msg(header=None)

    class TFBuffer:
        def lookup_transform(self, *a, **k):
            q = Msg(x=0.0, y=0.0, z=0.0, w=1.0)
            R = synth.R
            # build a quaternion from R
            w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
            x = (R[2, 1] - R[1, 2]) / (4 * w); y = (R[0, 2] - R[2, 0]) / (4 * w); z = (R[1, 0] - R[0, 1]) / (4 * w)
            q = Msg(x=x, y=y, z=z, w=w)
            t = Msg(x=synth.T[0], y=synth.T[1], z=synth.T[2])
            return Msg(transform=Msg(rotation=q, translation=t))

    class Broadcaster:
        def __init__(self, node): pass
        def sendTransform(self, t): sent.append(t)

    mods = {
        'rclpy': types.SimpleNamespace(init=lambda **k: None, ok=lambda: True, spin=lambda n: None,
                                       shutdown=lambda: None),
        'rclpy.node': types.SimpleNamespace(Node=Node),
        'rclpy.duration': types.SimpleNamespace(Duration=lambda seconds=0: None),
        'rclpy.time': types.SimpleNamespace(Time=lambda: None),
        'rclpy.qos': types.SimpleNamespace(qos_profile_sensor_data=None),
        'cv_bridge': types.SimpleNamespace(CvBridge=Bridge),
        'geometry_msgs': types.ModuleType('geometry_msgs'),
        'geometry_msgs.msg': types.SimpleNamespace(TransformStamped=lambda: Msg(
            header=Msg(stamp=None, frame_id=''), child_frame_id='',
            transform=Msg(translation=Msg(x=0, y=0, z=0), rotation=Msg(x=0, y=0, z=0, w=0)))),
        'rcl_interfaces': types.ModuleType('rcl_interfaces'),
        'rcl_interfaces.msg': types.SimpleNamespace(ParameterDescriptor=lambda **k: None),
        'sensor_msgs': types.ModuleType('sensor_msgs'),
        'sensor_msgs.msg': types.SimpleNamespace(CameraInfo=object, Image=object),
        'tf2_ros': types.SimpleNamespace(Buffer=TFBuffer, TransformListener=lambda b, n: None,
                                         TransformBroadcaster=Broadcaster),
    }
    sys.modules.update(mods)
    return sent, logs


SENT, LOGS = build_fake_ros()


def stamp(t):
    return Msg(sec=int(t), nanosec=int((t % 1) * 1e9))


def test_node_publishes_six_named_transforms():
    SENT.clear(); LOGS.clear(); sent, logs = SENT, LOGS
    from sc_task4a import ore_perception_4a as mod
    node = mod.ore_perception_4a()
    node.K = synth.K
    ores = [('azurite', 0.20, -0.25), ('azurite', 0.20, 0.25), ('malachite', 0.45, -0.25),
            ('malachite', 0.45, 0.25), ('vanadinite', 0.70, -0.25), ('vanadinite', 0.70, 0.25)]
    for i in range(40):
        img, depth = synth.render(ores, rng=np.random.default_rng(i))
        t = 100.0 + i * 0.1
        node.depths.append((t + 0.02, depth))            # depth arrives 20 ms off the colour stamp
        node.color_cb(Msg(header=Msg(stamp=stamp(t), frame_id='camera_color_optical_frame'), data=img))
    node.publish_cb()
    names = sorted(m.child_frame_id for m in sent)
    assert names == sorted(f'{k}_ore_{n}' for k in ('azurite', 'malachite', 'vanadinite') for n in (1, 2)), names
    assert all(m.header.frame_id == 'base_link' for m in sent)
    one = next(m for m in sent if m.child_frame_id == 'azurite_ore_1')
    assert abs(one.transform.translation.x - 0.20) < 0.006 and abs(one.transform.translation.y + 0.25) < 0.006
    node.log_cb()


def test_stale_depth_is_skipped():
    SENT.clear(); LOGS.clear(); sent, logs = SENT, LOGS
    from sc_task4a import ore_perception_4a as mod
    node = mod.ore_perception_4a()
    node.K = synth.K
    img, depth = synth.render([('azurite', 0.2, 0.0)])
    node.depths.append((50.0, depth))                     # 50 s old
    node.color_cb(Msg(header=Msg(stamp=stamp(100.0), frame_id='camera_color_optical_frame'), data=img))
    node.publish_cb()
    assert sent == []
    assert any(l[0] == 'warn' for l in logs)


def test_zero_intrinsics_are_ignored():
    SENT.clear(); LOGS.clear()
    from sc_task4a import ore_perception_4a as mod
    node = mod.ore_perception_4a()
    node.info_cb(Msg(k=[0.0] * 9))
    assert node.K is None
    node.info_cb(Msg(k=[600.0, 0, 320, 0, 600.0, 240, 0, 0, 1]))
    assert node.K is not None and node.K[0] == 600.0


def test_node_with_real_config_and_real_frames():
    '''The node's own callbacks, the real yaml, the real camera pose and three real frames from Slot 1.'''
    import yaml
    import test_core as tc
    SENT.clear(); LOGS.clear()
    from sc_task4a import ore_perception_4a as mod
    raw = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'ore_perception.yaml'))
                         )['ore_perception_node']['ros__parameters']
    Node = sys.modules['rclpy.node'].Node
    old_init = Node.__init__

    def init_with_yaml(self, name, **k):
        old_init(self, name, **k)
        self.overrides = dict(raw)
    Node.__init__ = init_with_yaml
    try:
        node = mod.ore_perception_4a()
    finally:
        Node.__init__ = old_init
    assert node.p.flatten is True and node.p.z_max == 0.35 and node.p.hsv['malachite'][0][1][0] == 92
    q = tc.REAL_Q / np.linalg.norm(tc.REAL_Q)
    node.tf_buffer = types.SimpleNamespace(lookup_transform=lambda *a, **k: Msg(transform=Msg(
        rotation=Msg(x=q[0], y=q[1], z=q[2], w=q[3]),
        translation=Msg(x=tc.REAL_T[0], y=tc.REAL_T[1], z=tc.REAL_T[2]))))
    node.K = tc.REAL_K
    frames = [tc.real_frame(k) for k in range(3)]
    for i in range(60):
        bgr, depth = frames[i % 3]
        t = 100.0 + i / 15.0
        node.depths.append((t + 0.01, depth))
        node.color_cb(Msg(header=Msg(stamp=stamp(t), frame_id='camera_color_optical_frame'), data=bgr))
    node.publish_cb()
    got = {m.child_frame_id: (m.transform.translation.x, m.transform.translation.y, m.transform.translation.z)
           for m in SENT}
    assert sorted(got) == sorted(f'{k}_ore_{n}' for k in ('azurite', 'malachite', 'vanadinite') for n in (1, 2)), got
    zs = [v[2] for v in got.values()]
    assert max(zs) - min(zs) < 1e-9 and 0.14 < zs[0] < 0.19, zs       # one flat plane
    assert abs(got['azurite_ore_1'][1] - 0.547) < 0.02 and abs(got['vanadinite_ore_2'][0] - 0.13) < 0.02, got
    node.log_cb()
