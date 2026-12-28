#!/usr/bin/env python3
"""ROS2 node: builds the DRTR teach submaps live from DRO's local maps.

Writes <output_path>/<sequence_id>/drtr/<id>.bin (see submap_builder.py), with the options of
the config_file parameter (config/config_submaps.yaml).
"""

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
import time

import numpy as np
import rclpy
import torch
from message_filters import Subscriber, TimeSynchronizer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image

from dre.msg import LocalMapInfo, RadarInfo
from submap_builder import SubmapBuilder, loadSubmapOpts

# Deep enough that no local map is dropped while a submap is written
kQueue = 100


class SubmapNode(Node):
    def __init__(self):
        super().__init__('submap_node')
        self.output_path = self.declare_parameter('output_path', '').value
        if not self.output_path:
            raise RuntimeError("Parameter 'output_path' must be set.")
        config_file = self.declare_parameter('config_file', '').value
        if not config_file:
            raise RuntimeError("Parameter 'config_file' must be set.")
        self.opts = loadSubmapOpts(config_file)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.builder = None
        self.sequence_id = None
        self.step_ms = 0.0

        self.create_subscription(RadarInfo, '/dre/radar/info', self.radarInfoCallback, 10)
        qos = QoSProfile(depth=kQueue)
        self.ts = TimeSynchronizer([Subscriber(self, Image, '/dro_local_map_image', qos_profile=qos),
                                    Subscriber(self, LocalMapInfo, '/dro_local_map_info', qos_profile=qos)], kQueue)
        self.ts.registerCallback(self.localMapCallback)
        self.get_logger().info(f"Submap node ready ({self.device}), options {self.opts}")

    def radarInfoCallback(self, msg):
        if self.sequence_id is None:
            self.sequence_id = msg.sequence_id
            out_dir = os.path.join(self.output_path, self.sequence_id, 'drtr')
            self.builder = SubmapBuilder(out_dir, self.sequence_id, self.device, self.opts)
            self.get_logger().info(f"Writing submaps to {out_dir}")

    def localMapCallback(self, image_msg, info_msg):
        if self.builder is None:
            self.get_logger().warning("Local map before the sequence ID is known; skipped.")
            return
        t0 = time.perf_counter()
        t_us = info_msg.header.stamp.sec * 1000000 + info_msg.header.stamp.nanosec // 1000
        img = np.frombuffer(image_msg.data, dtype=np.uint8).reshape(image_msg.height, image_msg.step)
        self.builder.step(t_us, (info_msg.x, info_msg.y, info_msg.theta), img[:, :image_msg.width],
                          info_msg.resolution)
        self.step_ms += 1000.0 * (time.perf_counter() - t0)
        n = self.builder.nb_frames
        if n % 100 == 0:
            self.get_logger().info(f"Frames: {n} | submaps: {self.builder.nb_submaps} | "
                                   f"avg time/frame: {self.step_ms / n:.1f} ms")


def main():
    rclpy.init()
    node = SubmapNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.builder is not None:
            n = max(node.builder.nb_frames, 1)
            node.get_logger().info(f"Done: {node.builder.nb_frames} frames, {node.builder.nb_submaps} submaps, "
                                   f"avg time/frame {node.step_ms / n:.1f} ms")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
