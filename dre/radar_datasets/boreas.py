import os

import cv2
import numpy as np
import pandas as pd
import yaml

from .base import RadarScan, RadarSequence, require

# Environment of each Boreas-RT sequence
BOREAS_RT_SEQUENCE_GROUPS = {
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
    "Forest": ["2025-07-18-10-33", "2025-07-18-11-00", "2025-07-18-11-25", "2025-07-18-11-53"],
    "Farm": ["2025-07-18-14-55", "2025-07-18-15-12", "2025-07-18-15-30", "2025-07-18-15-48",
             "2025-07-18-16-05", "2025-08-13-09-01", "2025-08-13-09-21", "2025-08-13-09-46",
             "2025-08-13-10-12", "2025-08-13-10-36"],
    "Freeway": ["2025-07-18-16-24", "2025-08-13-07-54", "2025-08-13-11-52"],
    "Urban": ["2025-08-06-06-33", "2025-08-06-07-05", "2025-08-06-07-41", "2025-08-06-08-35",
              "2025-08-06-10-48", "2025-08-06-11-32", "2025-08-06-12-20"],
}
# Original Boreas (2020-2021), all on the Glen Shields route (Boreas-RT's Suburbs), split at the
# radar upgrade of 2021-09-21 (pyboreas' radar_resolution_upgrade_time, after which it reads the
# scans at 0.04381 m per bin instead of 0.0596; 3360 bins per scan before, 6848 after). Neither
# half has up/down chirp alternation (constant chirp flags), so DRO runs them without Doppler.
BOREAS_SEQUENCE_GROUPS = {
    "GlenShields-0596": ["2020-11-26-13-58", "2020-12-01-13-26", "2020-12-04-14-00", "2020-12-18-13-44",
                         "2021-01-15-12-17", "2021-01-19-15-08", "2021-01-26-10-59", "2021-01-26-11-22",
                         "2021-02-02-14-07", "2021-02-09-12-55", "2021-03-02-13-38", "2021-03-09-14-23",
                         "2021-03-23-12-43", "2021-03-30-14-23", "2021-04-08-12-44", "2021-04-13-14-49",
                         "2021-04-15-18-55", "2021-04-20-14-11", "2021-04-22-15-00", "2021-04-29-15-55",
                         "2021-05-06-13-19", "2021-05-13-16-11", "2021-06-03-16-00", "2021-06-17-17-52",
                         "2021-06-29-18-53", "2021-06-29-20-43", "2021-07-20-17-33", "2021-07-27-14-43",
                         "2021-08-05-13-34", "2021-09-02-11-42", "2021-09-07-09-35", "2021-09-08-21-00",
                         "2021-09-14-20-00"],
    "GlenShields-04381": ["2021-10-05-15-35", "2021-10-15-12-35", "2021-10-22-11-36", "2021-10-26-12-35",
                          "2021-11-02-11-16", "2021-11-06-18-55", "2021-11-14-09-47", "2021-11-16-14-10",
                          "2021-11-23-14-27", "2021-11-28-09-18"],
}
# Groups of each dataset (batches/boreas_queue.py takes a dataset name for all of its groups)
DATASET_GROUPS = {"boreas_rt": list(BOREAS_RT_SEQUENCE_GROUPS), "boreas": list(BOREAS_SEQUENCE_GROUPS)}
SEQUENCE_GROUPS = {**BOREAS_RT_SEQUENCE_GROUPS, **BOREAS_SEQUENCE_GROUPS}
SEQUENCE_GROUP = {f"boreas-{s}": g for g, seqs in SEQUENCE_GROUPS.items() for s in seqs}


# Axes of the IMU body frame of Boreas' applanix/imu_raw.csv (x forward, y right, z down) in
# the applanix frame (x right, y forward, z up); fitted against applanix/imu.csv
R_APPLANIX_IMU_RAW = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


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
            T_radar_imu = T_radar_applanix.copy()
            # An Applanix export (with its post-processed imu.csv) has imu_raw.csv in the IMU
            # body frame; converted sequences (prepare_mulran.py) write it in the applanix frame
            if os.path.exists(self._file("applanix/imu.csv")):
                T_radar_imu[:3, :3] = T_radar_imu[:3, :3] @ R_APPLANIX_IMU_RAW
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
