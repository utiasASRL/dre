import os

import cv2
import numpy as np
import pandas as pd
import yaml

from .base import RadarScan, RadarSequence, require

# Environment of each Boreas-RT sequence
SEQUENCE_GROUPS = {
    "Suburbs": ["2024-12-03-12-54", "2024-12-05-14-25", "2025-01-08-10-59", "2025-01-08-11-22",
                "2025-01-08-12-28", "2025-02-15-16-58", "2025-02-15-17-19", "2025-02-21-14-51",
                "2025-02-22-11-32", "2025-02-22-12-26"],
    "Regional": ["2024-12-03-13-13", "2024-12-03-13-34", "2024-12-10-12-07", "2024-12-10-12-24",
                 "2024-12-10-12-38", "2024-12-10-12-56"],
    "Skyway": ["2024-12-04-11-45", "2024-12-04-11-56", "2024-12-04-12-08", "2024-12-04-12-19",
               "2024-12-04-12-34"],
    "Tunnel": ["2024-12-04-14-28", "2024-12-04-14-34", "2024-12-04-14-38", "2024-12-04-14-44",
               "2024-12-04-14-50", "2024-12-04-14-59", "2024-12-04-15-04", "2024-12-04-15-10",
               "2024-12-04-15-19", "2024-12-04-15-24"],
    "Industrial": ["2024-12-05-14-12", "2024-12-23-16-27", "2024-12-23-16-44", "2024-12-23-17-01",
                   "2024-12-23-17-18"],
    "UTIAS": ["2025-02-15-15-58", "2025-02-15-16-08", "2025-02-15-16-16", "2025-02-15-16-25",
              "2025-02-15-16-33", "2025-02-22-11-24", "2025-02-22-11-52", "2025-02-22-12-01",
              "2025-02-22-12-09", "2025-02-22-12-18"],
    "Forest": ["2025-07-18-10-00", "2025-07-18-10-33", "2025-07-18-11-00", "2025-07-18-11-25",
               "2025-07-18-11-53"],
    "Farm": ["2025-07-18-14-55", "2025-07-18-15-12", "2025-07-18-15-30", "2025-07-18-15-48",
             "2025-07-18-16-05", "2025-08-13-09-01", "2025-08-13-09-21", "2025-08-13-09-46",
             "2025-08-13-10-12", "2025-08-13-10-36"],
    "Freeway": ["2025-07-18-16-24", "2025-08-13-07-54", "2025-08-13-11-52"],
    "Urban": ["2025-08-06-06-33", "2025-08-06-07-05", "2025-08-06-07-41", "2025-08-06-08-35",
              "2025-08-06-10-48", "2025-08-06-11-32", "2025-08-06-12-20"],
}
SEQUENCE_GROUP = {f"boreas-{s}": g for g, seqs in SEQUENCE_GROUPS.items() for s in seqs}


class BoreasSequence(RadarSequence):
    """Boreas layout, including sequences converted to it (e.g. MulRan)."""

    name = "boreas"

    @staticmethod
    def matches(path):
        return all(os.path.isdir(os.path.join(path, d)) for d in ("radar", "calib", "applanix"))

    def __init__(self, path):
        super().__init__(path)
        # Sequences with the DMU IMU carry up/down chirp flags in column 10 of the scans
        self.has_dmu = os.path.exists(self._file("imu/dmu_imu.csv"))
        pb = require("pyboreas", "requirements.txt")
        self.boreas = pb.BoreasDataset(os.path.dirname(self.path), [[self.sequence_id]])
        self.frames = self.boreas.radar_frames

        self.resolution = None
        misc = self._file("calib/misc_calibrations.yaml")
        if os.path.exists(misc):
            with open(misc) as f:
                self.resolution = (yaml.safe_load(f) or {}).get("radar_resolution")

    def _file(self, rel):
        return os.path.join(self.path, rel)

    def _calib(self, name):
        return np.loadtxt(self._file(f"calib/{name}.txt"))

    def scan_stamps_us(self):
        return np.array([int(f.frame) for f in self.frames], dtype=np.int64)

    def load_scan(self, i):
        radar = self.frames[i]
        radar.load_data()
        if self.has_dmu:
            chirps = cv2.imread(self._file(f"radar/{radar.frame}.png"), cv2.IMREAD_GRAYSCALE)[:, 10]
        else:
            chirps = np.full(radar.polar.shape[0], 255, dtype=np.uint8)
        scan = RadarScan(
            stamp_us=int(radar.frame),
            times_us=np.asarray(radar.timestamps, dtype=np.int64).ravel(),
            azimuths=np.asarray(radar.azimuths).ravel(),
            chirps=chirps,
            polar=radar.polar,
            resolution=self.resolution if self.resolution is not None else radar.resolution,
        )
        radar.unload_data()
        return scan

    def imu(self):
        T_radar_applanix = self._calib("T_radar_lidar") @ np.linalg.inv(self._calib("T_applanix_lidar"))
        if self.has_dmu:
            df = pd.read_csv(self._file("imu/dmu_imu.csv"))
            times_us = df["time"].values * 1e-3
            gyro = df[["wx", "wy", "wz"]].values
            T_radar_imu = T_radar_applanix @ self._calib("T_applanix_dmu")
        else:
            df = pd.read_csv(self._file("applanix/imu_raw.csv"))
            times_us = df["GPSTime"].values * 1e6
            gyro = df[["angvel_x", "angvel_y", "angvel_z"]].values
            T_radar_imu = T_radar_applanix
        return times_us, (T_radar_imu[:3, :3] @ gyro.T).T

    def gt_radar_poses(self):
        path = self._file("applanix/radar_poses.csv")
        if not os.path.exists(path):
            return None
        odometry = require("pyboreas.utils.odometry", "requirements.txt")
        # Planar, as in the Boreas 2D odometry benchmark
        T_radar_world, times_us = odometry.read_traj_file_gt(path, np.eye(4), 2)
        return np.array(times_us, dtype=np.int64), np.linalg.inv(np.array(T_radar_world))

    def sequence_group(self):
        return SEQUENCE_GROUP.get(self.sequence_id)
