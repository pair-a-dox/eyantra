'''
"ros2 run sc_task4a ore_perception_4a" (no launch file, no params file) must use the same numbers as
"ros2 launch sc_task4a task4a.launch.py". ROS is not installed where this was written, so the node
is the stand-in from test_node_smoke.py.
'''
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
import test_node_smoke  # noqa: E402,F401  (installs the stand-in modules)
import yaml  # noqa: E402

YAML = os.path.join(os.path.dirname(__file__), '..', 'config', 'ore_perception.yaml')


class FakeParam:
    def __init__(self, v): self.value = v


class FakeNode:
    '''declare_parameter returns the override when there is one, like ROS does.'''
    def __init__(self, overrides=None): self.overrides = overrides or {}
    def declare_parameter(self, name, default, desc=None): return FakeParam(self.overrides.get(name, default))


def same(a, b):
    return vars(a) == vars(b)


def test_defaults_come_from_the_yaml():
    from sc_task4a import ore_perception_4a as mod
    d, src = mod.load_defaults(YAML)
    assert d['hsv_azurite'] == [98, 105, 45, 122, 255, 255] and src == YAML


def test_ros2_run_equals_ros2_launch():
    from sc_task4a import ore_perception_4a as mod
    d, _ = mod.load_defaults(YAML)
    launch = mod.read_params(FakeNode(overrides=yaml.safe_load(open(YAML))['ore_perception_node']['ros__parameters']))
    run = mod.read_params(FakeNode(), d)
    assert same(launch, run)
    assert run.hsv['azurite'] == [((98, 105, 45), (122, 255, 255))]
    assert run.hull_max == 0.009 and run.window == 40 and run.z_max == 0.35 and run.flatten is True


def test_override_still_wins():
    from sc_task4a import ore_perception_4a as mod
    d, _ = mod.load_defaults(YAML)
    p = mod.read_params(FakeNode(overrides={'hull_max': 0.02, 'hsv_azurite': [90, 100, 40, 120, 255, 255]}), d)
    assert p.hull_max == 0.02 and p.hsv['azurite'] == [((90, 100, 40), (120, 255, 255))]


def test_missing_file_falls_back_and_says_so():
    from sc_task4a import ore_perception_4a as mod
    d, src = mod.load_defaults('/nonexistent/x.yaml')
    assert d == {} and src.startswith('NONE')
    p = mod.read_params(FakeNode(), d)
    assert p.hull_max == 0.0            # the built-in values, as before
