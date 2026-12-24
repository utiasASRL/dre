#!/usr/bin/env python3

# Replays a recorded sequence as ROS 2 topics: radar image, radar info and IMU (gyro in the radar frame)
import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu

from dre.msg import RadarInfo
from radar_datasets import open_sequence


def to_stamp(header, t_us):
    header.stamp.sec = int(t_us // 1_000_000)
    header.stamp.nanosec = int(t_us % 1_000_000) * 1000


class DatasetPlayerNode(Node):
    # IMU published past the end of the last scan before playback stops. Must stay below
    # the 1.5 s lookahead of odomCallback, or no_wait playback never ends.
    IMU_TAIL_MARGIN_US = 0.25e6

    def trailingImuDone(self, next_imu_idx):
        """Enough IMU published to cover the last scan (the remaining IMU tail is useless)."""
        if next_imu_idx >= len(self.imu_timestamps):
            return True
        if self.last_published_radar_end is None:
            return False
        return (self.imu_timestamps[next_imu_idx]
                > self.last_published_radar_end + self.IMU_TAIL_MARGIN_US)

    def getElapsedTime(self):
        return ((time.time() * 1e6) - self.actual_time_origin) * self.playback_rate

    def loadNextRadar(self, next_radar_idx, block=True):
        """Set self.next_radar to scan next_radar_idx, loaded ahead by the prefetch threads.

        Scans are read in the background, up to prefetch_depth ahead. With block=False this
        returns False (leaving next_radar None) while the scan is still loading, so a slow
        read (e.g. a network drive under load) never holds up the IMU stream: dro_node
        tolerates a late scan, but gives up on a scan whose trailing IMU is late.
        """
        while self.prefetch and self.prefetch[0][0] < next_radar_idx:
            self.prefetch.popleft()[1].cancel()
        if not self.prefetch or self.prefetch[0][0] != next_radar_idx:
            self.prefetch.clear()
            self.prefetch_next = next_radar_idx
            self.topUpPrefetch()
        if not block and not self.prefetch[0][1].done():
            return False
        self.next_radar = self.prefetch.popleft()[1].result()
        self.topUpPrefetch()
        return True

    def topUpPrefetch(self):
        while len(self.prefetch) < self.prefetch_depth and self.prefetch_next < self.num_frames:
            idx = self.prefetch_next
            self.prefetch.append((idx, self.prefetch_pool.submit(self.sequence.load_scan, idx)))
            self.prefetch_next += 1

    def __init__(self, sequence_path, playback_rate, no_wait=False, start_frame=0, nb_frames=-1,
                 dataset=None, prefetch_depth=16, prefetch_threads=4):
        super().__init__('dataset_player_node')

        self.playback_rate = playback_rate
        self.no_wait = no_wait

        # Used to confirm dro_node processed the last scan before shutting down
        self.last_odom_stamp = None
        self.last_published_radar_timestamp = None
        self.last_published_radar_end = None
        self.odom_sub = self.create_subscription(Odometry, 'dro_odometry', self.odomCallback, 10)

        try:
            self.sequence = open_sequence(sequence_path, dataset)
        except (OSError, ValueError) as e:
            self.get_logger().error(str(e))
            return
        sequence_id = self.sequence.sequence_id
        self.get_logger().info(
            f"Sequence {sequence_id} ({self.sequence.name} dataset) from {self.sequence.path}")

        self.imu_timestamps, self.imu_gyr = self.sequence.imu()
        self.get_logger().warning(f"Loaded {len(self.imu_timestamps)} IMU measurements.")
        self.get_logger().warning("IMU accelerometer measurements are not published in this version, and the GYR measurements are already projected to the radar frame.")

        scan_stamps = self.sequence.scan_stamps_us()
        next_radar_idx = start_frame
        num_frames = len(scan_stamps)
        if nb_frames > 0:
            num_frames = min(num_frames, start_frame + nb_frames)
            # Stop the IMU shortly after the last scan played
            keep = self.imu_timestamps <= scan_stamps[num_frames - 1] + 1.5e6
            self.imu_timestamps = self.imu_timestamps[keep]
            self.imu_gyr = self.imu_gyr[keep]
        # Start the IMU shortly before the first scan played: a long lead-in (the Applanix IMU
        # of the original Boreas starts ~20 s before the radar, or any --start_frame) would go
        # out as one burst larger than the IMU queues, and lost IMU leaves dro_node without gyro
        # (the scan stamp is mid-scan: 1 s before it is well before the scan's first azimuth)
        keep = self.imu_timestamps >= scan_stamps[next_radar_idx] - 1.0e6
        self.imu_timestamps = self.imu_timestamps[keep]
        self.imu_gyr = self.imu_gyr[keep]
        self.num_frames = num_frames
        self.prefetch_depth = max(1, prefetch_depth)
        self.prefetch_pool = ThreadPoolExecutor(max_workers=max(1, prefetch_threads),
                                                thread_name_prefix='scan_prefetch')
        self.prefetch = deque()   # (scan index, future), in index order
        self.prefetch_next = next_radar_idx
        next_imu_idx = 0
        self.loadNextRadar(next_radar_idx)
        data_time_origin = self.next_radar.times_us[0] - 1e6
        while(self.imu_timestamps[next_imu_idx] < data_time_origin):
            next_imu_idx += 1

        # Queue as deep as dro_node's IMU subscription: in offline mode (-r 0) the IMU goes out
        # in bursts (everything up to 1.5 s past each odometry message)
        imu_pub = self.create_publisher(Imu, '/dre/imu', 1000)
        radar_image_pub = self.create_publisher(Image, '/dre/radar/image', 10)
        radar_info_pub = self.create_publisher(RadarInfo, '/dre/radar/info', 10)
        bridge = CvBridge()

        # Wait for the subscribers (dro_node) to be matched: messages published before
        # discovery completes are dropped, and with prefetched scans the first few go out
        # within milliseconds, so all of them could be lost and playback would never start.
        deadline = time.time() + 30.0
        pubs = (imu_pub, radar_image_pub, radar_info_pub)
        while any(p.get_subscription_count() == 0 for p in pubs) and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if any(p.get_subscription_count() == 0 for p in pubs):
            self.get_logger().warning("No subscriber on the radar/IMU topics after 30 s; playing anyway.")

        if self.no_wait:
            # Publish the first scan straight away, then advance on each odometry message
            self.next_time = self.next_radar.times_us[-1] + 0.5e6

        self.actual_time_origin = time.time() * 1e6
        if self.no_wait:
            data_time_origin = 0.0

        while True:
            if self.next_radar is None and next_radar_idx < num_frames:
                self.loadNextRadar(next_radar_idx, block=False)

            if not self.no_wait:
                elapsed_actual_time = self.getElapsedTime()
            else:
                elapsed_actual_time = self.next_time

            if(self.next_radar is not None) and (elapsed_actual_time > (self.next_radar.times_us[-1] - data_time_origin)):
                self.get_logger().info("Publishing radar frame " + str(next_radar_idx) + " / " + str(num_frames))

                self.last_published_radar_timestamp = self.next_radar.stamp_us * 1e-6
                self.last_published_radar_end = self.next_radar.times_us[-1]

                radar_image_msg = bridge.cv2_to_imgmsg(self.next_radar.polar, encoding="32FC1")
                to_stamp(radar_image_msg.header, self.next_radar.stamp_us)
                radar_image_msg.header.frame_id = "radar"
                radar_image_pub.publish(radar_image_msg)

                radar_info_msg = RadarInfo()
                radar_info_msg.header = radar_image_msg.header
                radar_info_msg.azimuth = np.asarray(self.next_radar.azimuths, dtype=np.float32).ravel().tolist()
                radar_info_msg.timestamps = np.asarray(self.next_radar.times_us, dtype=np.int64).ravel().tolist()
                radar_info_msg.resolution = float(self.next_radar.resolution)
                radar_info_msg.chirps = np.asarray(self.next_radar.chirps, dtype=np.uint8).ravel().tolist()
                radar_info_msg.sequence_id = sequence_id
                radar_info_pub.publish(radar_info_msg)

                next_radar_idx += 1
                self.next_radar = None   # the next one is picked up once loaded, see loop top

            # Every IMU measurement that is due: one per loop falls behind the scans in offline mode
            while (next_imu_idx < len(self.imu_timestamps)) and (elapsed_actual_time > (self.imu_timestamps[next_imu_idx] - data_time_origin)):
                imu_msg = Imu()
                imu_msg.header.stamp.sec = int(self.imu_timestamps[next_imu_idx] * 1e-6)
                imu_msg.header.stamp.nanosec = int((self.imu_timestamps[next_imu_idx] % 1e6) * 1e3)
                imu_msg.header.frame_id = "radar"
                imu_msg.angular_velocity.x = self.imu_gyr[next_imu_idx, 0]
                imu_msg.angular_velocity.y = self.imu_gyr[next_imu_idx, 1]
                imu_msg.angular_velocity.z = self.imu_gyr[next_imu_idx, 2]
                imu_msg.angular_velocity_covariance[:] = -1
                imu_msg.linear_acceleration_covariance[:] = -1
                imu_pub.publish(imu_msg)

                next_imu_idx += 1

            # Offline, across a radar dropout: once dro_node has processed the last scan and the IMU
            # is out up to next_time, step towards the next scan, 1 s of IMU at a time (all at once
            # would overflow the IMU queues)
            if (self.no_wait and self.next_radar is not None
                    and elapsed_actual_time <= self.next_radar.times_us[-1]
                    and (next_imu_idx >= len(self.imu_timestamps)
                         or self.imu_timestamps[next_imu_idx] >= self.next_time)
                    and self.last_published_radar_timestamp is not None
                    and self.last_odom_stamp is not None
                    and self.last_odom_stamp >= self.last_published_radar_timestamp - 1e-3):
                self.next_time = min(self.next_time + 1.0e6, self.next_radar.times_us[-1] + 1.0)
                time.sleep(0.02)

            if not self.no_wait:
                time.sleep(0.001)

            if (next_radar_idx >= num_frames) and self.trailingImuDone(next_imu_idx):
                self.get_logger().info("Finished playing all data.")
                break

            rclpy.spin_once(self, timeout_sec=0.001)

        self.prefetch_pool.shutdown(wait=False, cancel_futures=True)

        # Wait for dro_node to confirm (via dro_odometry) it processed the last scan
        self.get_logger().info("Waiting for dro_node to confirm the last radar frame was processed...")
        max_wait_deadline = time.time() + 10.0
        while time.time() < max_wait_deadline:
            if (self.last_published_radar_timestamp is not None
                    and self.last_odom_stamp is not None
                    and self.last_odom_stamp >= self.last_published_radar_timestamp - 1e-3):
                self.get_logger().info("Confirmed: last radar frame has been processed.")
                break
            rclpy.spin_once(self, timeout_sec=0.05)
        else:
            self.get_logger().warning(
                "Timed out waiting for confirmation of the last radar frame being processed; "
                "some tail-end frames may be missing from the output.")

    def odomCallback(self, msg):
        self.last_odom_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.no_wait:
            self.next_time = msg.header.stamp.sec * 1e6 + msg.header.stamp.nanosec * 1e-3 + 1.5e6
            self.get_logger().info(f"Received odometry message, setting next_time to {self.next_time} microseconds")


def main():
    parser = argparse.ArgumentParser(description='Dataset player node')
    parser.add_argument('-p', '--sequence_path', type=str, required=True, help='Path to the sequence folder')
    parser.add_argument('-d', '--dataset', type=str, default=None, help='Dataset adapter to use (default: detected from the folder)')
    parser.add_argument('-r', '--playback_rate', type=float, default=1.0, help='Playback rate (1.0 = real-time). Set to 0 to publish each scan as soon as the previous one has been processed by the DRO node, ignoring the timestamps.')
    parser.add_argument('-s', '--start_frame', type=int, default=0, help='Index of the first radar frame to play')
    parser.add_argument('-n', '--nb_frames', type=int, default=-1, help='Number of radar frames to play (all the remaining ones if <= 0)')
    parser.add_argument('--prefetch', type=int, default=16, help='Number of radar scans loaded ahead in the background')
    parser.add_argument('--prefetch_threads', type=int, default=4, help='Threads loading scans ahead (parallel reads hide the latency of network drives)')
    args = parser.parse_args()

    rclpy.init()
    DatasetPlayerNode(args.sequence_path, args.playback_rate, args.playback_rate == 0,
                      args.start_frame, args.nb_frames, args.dataset,
                      args.prefetch, args.prefetch_threads)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
