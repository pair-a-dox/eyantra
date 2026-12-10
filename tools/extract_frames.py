#!/usr/bin/env python3
'''
Turns a rosbag2 recorded in Slot 1 into plain files you can tune against at home.

  python3 tools/extract_frames.py ~/slot1_a frames/ --every 3

Needs ROS 2 Jazzy sourced (rosbag2_py, rclpy, sensor_msgs). Writes into frames/:
  NNNN_color.png      colour image (BGR)
  NNNN_depth.npy      depth in metres, NaN = no reading, same size as the colour image
  meta.json           intrinsics K, camera -> base_link rotation R and translation t, encodings,
                      stamps, and the colour/depth time gap of every pair
'''

import argparse
import json
import os

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

COLOR = '/camera/camera/color/image_raw'
DEPTH = '/camera/camera/aligned_depth_to_color/image_raw'
INFO = '/camera/camera/color/camera_info'
BASE = 'base_link'


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def to_bgr(m):
    ch = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}[m.encoding]
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * ch].reshape(m.height, m.width, ch)
    if m.encoding == 'rgb8':
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    if m.encoding == 'rgba8':
        return cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
    if m.encoding == 'bgra8':
        return cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)
    if m.encoding == 'mono8':
        return cv2.cvtColor(a[:, :, 0], cv2.COLOR_GRAY2BGR)
    return a.copy()


def to_metres(m):
    if m.encoding == '16UC1':
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, -1)[:, :m.width].astype(np.float32) / 1000.0
    elif m.encoding == '32FC1':
        d = np.frombuffer(m.data, np.float32).reshape(m.height, -1)[:, :m.width].copy()
    else:
        raise SystemExit(f'unsupported depth encoding {m.encoding}')
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def chain_to_base(edges, frame):
    '''Compose static transforms child -> parent -> ... -> base_link.'''
    R, t = np.eye(3), np.zeros(3)
    while frame != BASE:
        if frame not in edges:
            raise SystemExit(f'no static transform chain from {frame} to {BASE} in the bag')
        parent, (Rp, tp) = edges[frame]
        R, t = Rp @ R, Rp @ t + tp
        frame = parent
    return R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('out')
    ap.add_argument('--every', type=int, default=3, help='keep every Nth colour frame')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    storage = rosbag2_py.StorageOptions(uri=a.bag, storage_id='')
    conv = rosbag2_py.ConverterOptions('', '')
    rd = rosbag2_py.SequentialReader()
    rd.open(storage, conv)
    types = {t.name: get_message(t.type) for t in rd.get_all_topics_and_types()}

    colors, depths, K, edges, frame_id = [], [], None, {}, None
    while rd.has_next():
        topic, raw, _ = rd.read_next()
        if topic == COLOR:
            m = deserialize_message(raw, types[topic])
            colors.append((stamp(m.header), m))
            frame_id = m.header.frame_id
        elif topic == DEPTH:
            m = deserialize_message(raw, types[topic])
            depths.append((stamp(m.header), m))
        elif topic == INFO and K is None:
            K = list(deserialize_message(raw, types[topic]).k)
        elif topic in ('/tf_static', '/tf'):
            for tr in deserialize_message(raw, types[topic]).transforms:
                q, t = tr.transform.rotation, tr.transform.translation
                edges[tr.child_frame_id] = (tr.header.frame_id,
                                            (quat_to_matrix((q.x, q.y, q.z, q.w)), np.array([t.x, t.y, t.z])))
    if not colors or not depths or K is None:
        raise SystemExit(f'missing data: colour {len(colors)}, depth {len(depths)}, camera_info {K is not None}')
    R, t = chain_to_base(edges, frame_id)

    pairs = []
    ds = np.array([s for s, _ in depths])
    for i, (s, m) in enumerate(colors):
        if i % a.every:
            continue
        j = int(np.argmin(np.abs(ds - s)))
        n = len(pairs)
        cv2.imwrite(os.path.join(a.out, f'{n:04d}_color.png'), to_bgr(m))
        np.save(os.path.join(a.out, f'{n:04d}_depth.npy'), to_metres(depths[j][1]))
        pairs.append({'color_stamp': s, 'depth_stamp': depths[j][0], 'dt': depths[j][0] - s})

    meta = {'K': K, 'R': R.tolist(), 't': t.tolist(), 'frame_id': frame_id,
            'color_encoding': colors[0][1].encoding, 'depth_encoding': depths[0][1].encoding,
            'size': [colors[0][1].width, colors[0][1].height],
            'n_color_in_bag': len(colors), 'n_depth_in_bag': len(depths), 'pairs': pairs}
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    dts = np.abs([p['dt'] for p in pairs])
    dur = colors[-1][0] - colors[0][0]
    print(f'{len(pairs)} pairs written to {a.out}')
    print(f'colour {meta["color_encoding"]} depth {meta["depth_encoding"]} size {meta["size"]}')
    print(f'colour rate about {len(colors) / dur:.1f} Hz, depth about {len(depths) / dur:.1f} Hz (bag length {dur:.1f} s)')
    print(f'colour/depth gap: median {np.median(dts) * 1000:.1f} ms, max {dts.max() * 1000:.1f} ms')
    print(f'K = {K}')
    print(f'camera -> {BASE}: t = {np.round(t, 4).tolist()}')


if __name__ == '__main__':
    main()
