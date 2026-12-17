import os

import numpy as np
import pandas as pd

from .base import RadarScan, RadarSequence, require


class CanoeSequence(RadarSequence):
    """CANOE dataset (radar without Doppler)."""

    name = "canoe"

    @staticmethod
    def matches(path):
        return all(os.path.isdir(os.path.join(path, d)) for d in ("radar", "calib", "novatel"))

    def __init__(self, path):
        super().__init__(path)
        sequence = require("pycanoe.data.sequence", "requirements-canoe.txt")
        self.sequence = sequence.Sequence(os.path.dirname(self.path), [self.sequence_id])
        self.frames = self.sequence.radar_frames

    def scan_stamps_us(self):
        return np.array([int(f.frame) for f in self.frames], dtype=np.int64)

    def load_scan(self, i):
        radar = self.frames[i]
        radar.load_data()
        scan = RadarScan(
            stamp_us=int(radar.frame),
            times_us=np.asarray(radar.timestamps, dtype=np.int64).ravel(),
            azimuths=np.asarray(radar.azimuths, dtype=np.float64).ravel(),
            chirps=np.full(radar.polar.shape[0], 255, dtype=np.uint8),
            polar=radar.polar,
            # Range = bin * resolution * gain + offset (the offset is in the DRO config)
            resolution=radar.resolution * radar.gain,
        )
        radar.unload_data()
        return scan

    def imu(self):
        calib = self.sequence.calib
        T_radar_imu = np.linalg.inv(calib.T_lidar_radar) @ calib.T_lidar_imu
        df = pd.read_csv(self.sequence.imu_csv_path)
        return df["time"].values, (T_radar_imu[:3, :3] @ df[["wx", "wy", "wz"]].values.T).T

    def gt_radar_poses(self):
        path = os.path.join(self.sequence.novatel_root, "radar_poses.csv")
        if not os.path.exists(path):
            return None
        odometry = require("pycanoe.utils.odometry", "requirements-canoe.txt")
        T_radar_world, times_us = odometry.read_traj_file_gt(path, np.eye(4), 2)
        return np.array(times_us, dtype=np.int64), np.linalg.inv(np.array(T_radar_world))
