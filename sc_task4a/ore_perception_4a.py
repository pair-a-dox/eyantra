#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  Task 4A: finds the six ores on the real arena with the RealSense camera and publishes
*  each one's top face as a tf2 transform in base_link. All the image / depth / identity
*  logic is in core.py; this file only connects it to ROS.
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          2199
# Author List:      Team 2199
# Filename:         ore_perception_4a.py
# Functions:        load_defaults, read_params, main
# Nodes:
#                   Publishing Topics  - [ /tf, /ore_debug/image (optional) ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info,
#                                          /tf_static ]


################### IMPORT MODULES #######################

import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from sc_task4a import core


##################### TASK CONSTANTS #######################

PARENT = 'base_link'
DEFAULT_CAM_FRAME = 'camera_color_optical_frame'

# Numeric parameters that map one-to-one onto core.Params fields.
NUMERIC = ['ref_width', 'min_area', 'max_area', 'open_px', 'ring_px', 'ring_v_max', 'use_ring',
           'min_depth', 'max_depth', 'erode_px', 'min_depth_px', 'top_z_tol',
           'size_min', 'size_max', 'hull_min', 'hull_max', 'z_min', 'z_max', 'x_min', 'x_max', 'y_min', 'y_max',
           'match_dist', 'window', 'min_hits', 'lock_hits', 'min_sep', 'height_tol', 'z_offset',
           'flatten', 'flat_pool', 'flat_min', 'flat_tol']


##################### HELPER FUNCTIONS #######################

def load_defaults(path=None):
    '''
    Description:    Reads the real-camera values from config/ore_perception.yaml (installed in the
                    package share folder) so that "ros2 run sc_task4a ore_perception_4a" behaves
                    like "ros2 launch sc_task4a task4a.launch.py". Values given on the command line
                    or by the launch file still win, because they override these defaults.
    Returns:        (dict of parameter values, text saying where they came from)
    '''

    try:
        if path is None:
            from ament_index_python.packages import get_package_share_directory
            path = os.path.join(get_package_share_directory('sc_task4a'), 'config', 'ore_perception.yaml')
        import yaml
        with open(path) as handle:
            values = yaml.safe_load(handle)['ore_perception_node']['ros__parameters']
        return dict(values), path
    except Exception as error:      # never stop the node because the file is missing
        return {}, f'NONE, built-in simulation defaults ({type(error).__name__}: {error})'


def read_params(node, defaults=None):
    '''
    Description:    Declares every tunable number as a ROS parameter (so the yaml file can
                    change it) and returns them as core.Params.
                    dynamic_typing lets the yaml say 40 or 40.0 for the same number.
    '''

    defaults = defaults or {}
    loose = ParameterDescriptor(dynamic_typing=True)
    p = core.Params()
    for kind in core.KINDS:
        flat = [v for lo, hi in core.SIM_HSV[kind] for v in (*lo, *hi)]
        flat = list(defaults.get(f'hsv_{kind}', flat))
        got = list(node.declare_parameter(f'hsv_{kind}', flat, loose).value)
        if len(got) == 0 or len(got) % 6 != 0:
            raise ValueError(f'hsv_{kind} needs groups of 6 numbers (H S V low, H S V high)')
        p.hsv[kind] = [(tuple(int(v) for v in got[i:i + 3]), tuple(int(v) for v in got[i + 3:i + 6]))
                       for i in range(0, len(got), 6)]
    for name in NUMERIC:
        default = getattr(p, name)
        value = node.declare_parameter(name, defaults.get(name, default), loose).value
        setattr(p, name, type(default)(value))
    return p


##################### CLASS DEFINITION #######################

class ore_perception_4a(Node):
    '''
    ___CLASS___

    Description:    Detects the ores in every colour frame, pairs it with the depth frame
                    taken at the same time, feeds the 3D points to the tracker, and
                    broadcasts every confirmed ore at a fixed rate.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ore_perception_4a
        '''

        super().__init__('ore_perception_node')   # use_sim_time comes from the launch file

        loose = ParameterDescriptor(dynamic_typing=True)
        defaults, self.defaults_from = load_defaults()
        self.p = read_params(self, defaults)
        self.max_dt = float(self.declare_parameter('max_dt', defaults.get('max_dt', 0.1), loose).value)
        self.publish_hz = float(self.declare_parameter('publish_hz', defaults.get('publish_hz', 10.0), loose).value)
        self.log_period = float(self.declare_parameter('log_period', defaults.get('log_period', 5.0), loose).value)
        self.debug_image = bool(self.declare_parameter('debug_image', False, loose).value)
        self.log_tracks = bool(self.declare_parameter('log_tracks', False, loose).value)
        self.process_every = int(self.declare_parameter('process_every', 1, loose).value)

        self.bridge = CvBridge()
        self.tracker = core.Tracker(self.p)
        self.K = None
        self.depths = deque(maxlen=10)       # (stamp in seconds, metres image)
        self.cam = {}                        # frame id -> (R, t)
        self.frames = 0
        self.last_frame = None               # when the last colour frame was processed
        self.rejects = {}                    # why blobs were thrown out, for the log

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.debug_pub = self.create_publisher(Image, '/ore_debug/image', 1) if self.debug_image else None

        # The camera driver may publish best-effort. A best-effort subscriber works with
        # both best-effort and reliable publishers, so we use sensor-data QoS.
        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info',
                                 self.info_cb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw',
                                 self.depth_cb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/camera/color/image_raw',
                                 self.color_cb, qos_profile_sensor_data)
        self.create_timer(1.0 / self.publish_hz, self.publish_cb)
        self.create_timer(self.log_period, self.log_cb)


    def info_cb(self, msg):
        '''
        Description:    Stores the intrinsics. Read at run time, never hard-coded.
        '''

        k = list(msg.k)
        if len(k) != 9 or k[0] <= 0.0 or k[4] <= 0.0:
            self.get_logger().warn(f'camera_info has unusable intrinsics {k[:5]}, ignored',
                                   throttle_duration_sec=5.0)
            return
        self.K = k


    def depth_cb(self, msg):
        '''
        Description:    Keeps the last few depth images (in metres) with their time stamp.
        '''

        try:
            arr = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
            d = core.depth_to_metres(arr, msg.encoding)
        except Exception as e:
            self.get_logger().warn(f'depth image not usable: {e}', throttle_duration_sec=5.0)
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.depths.append((stamp, d))


    def camera_pose(self, frame):
        '''
        Description:    Rotation and translation of `frame` in base_link, from the static TF.
        '''

        if frame in self.cam:
            return self.cam[frame]
        try:
            tf = self.tf_buffer.lookup_transform(PARENT, frame, Time(), timeout=Duration(seconds=0.2))
        except Exception as e:
            self.get_logger().warn(f'no transform {PARENT} <- {frame} yet: {e}', throttle_duration_sec=5.0)
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        self.cam[frame] = (core.quat_to_matrix((q.x, q.y, q.z, q.w)), np.array([t.x, t.y, t.z]))
        return self.cam[frame]


    def color_cb(self, msg):
        '''
        Description:    One colour frame: detect, add depth, update the tracker.
        '''

        self.frames += 1
        if self.frames % self.process_every != 0:
            return
        if self.K is None or not self.depths:
            return
        pose = self.camera_pose(msg.header.frame_id or DEFAULT_CAM_FRAME)
        if pose is None:
            return
        R, t = pose
        self.tracker.cam = t                 # camera position, used by the flat-plane step

        # Depth taken closest in time to this colour frame.
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        s, depth = min(self.depths, key=lambda sd: abs(sd[0] - stamp))
        if abs(s - stamp) > self.max_dt:
            self.get_logger().warn(f'colour and depth differ by {abs(s - stamp):.3f} s, frame skipped',
                                   throttle_duration_sec=5.0)
            return

        bgr = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        if depth.shape != bgr.shape[:2]:
            self.get_logger().warn(f'depth {depth.shape} and colour {bgr.shape[:2]} sizes differ',
                                   throttle_duration_sec=5.0)
            return

        dets, shown = [], []
        for c in core.detect(bgr, self.p, self.rejects):
            xyz = core.face_point(c.mask, depth, self.K, R, t, self.p, self.rejects)
            if xyz is not None:
                dets.append((c.kind, xyz))
                shown.append((c, xyz))
        self.tracker.update(dets)
        self.last_frame = time.monotonic()    # for the 'camera went quiet' warning

        if self.debug_pub is not None:
            self.draw_debug(bgr, shown, msg.header)


    def draw_debug(self, bgr, shown, header):
        '''
        Description:    Publishes the colour image with the accepted faces outlined.
        '''

        out = bgr.copy()
        for c, xyz in shown:
            cnts, _ = cv2.findContours(c.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (0, 255, 255), 2)
            cv2.putText(out, f'{c.kind[:3]} {xyz[0]:.2f},{xyz[1]:.2f},{xyz[2]:.2f}', (c.u - 40, c.v - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        msg = self.bridge.cv2_to_imgmsg(out, 'bgr8')
        msg.header = header
        self.debug_pub.publish(msg)


    def publish_cb(self):
        '''
        Description:    Broadcasts every confirmed ore, base_link as parent, at publish_hz.
                        Runs on a timer, so the transforms keep coming even when a frame fails.
        '''

        now = self.get_clock().now().to_msg()
        for name, p in self.tracker.named().items():
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = PARENT
            t.child_frame_id = name
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p
            t.transform.rotation.w = 1.0
            self.broadcaster.sendTransform(t)


    def log_cb(self):
        '''
        Description:    One line every few seconds: what is published and why blobs were dropped.
        '''

        named = self.tracker.named()
        waiting = [n for n, ok in (('camera_info', self.K is not None), ('depth', bool(self.depths)),
                                   ('tf', bool(self.cam))) if not ok]
        if waiting:
            self.get_logger().warn(f'still waiting for: {", ".join(waiting)} | colour frames {self.frames}')
        if self.last_frame is not None:
            quiet = time.monotonic() - self.last_frame
            if quiet > 2 * self.log_period:
                self.get_logger().warn(f'no usable colour frame for {quiet:.0f} s: the camera stream stopped or '
                                       f'is skipped; the last known ore positions keep being published')
        text = ', '.join(f'{k}=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})' for k, p in sorted(named.items()))
        if self.log_tracks:
            self.get_logger().info('tracks: ' + ' | '.join(self.tracker.summary()))
        self.get_logger().info(f'{len(named)}/6 ores | frames {self.frames} | rejected {self.rejects} | {text}')


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Creates the node and spins it.
    '''

    rclpy.init(args=sys.argv)
    node = ore_perception_4a()
    p = node.p
    node.get_logger().info(f'Node created: Task 4A ore perception v10c | flatten={p.flatten} hull={p.hull_min}-{p.hull_max} '
                           f'z={p.z_min}-{p.z_max} z_offset={p.z_offset} | hsv_azurite={p.hsv["azurite"]} | '
                           f'defaults from: {node.defaults_from}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':

    main()
