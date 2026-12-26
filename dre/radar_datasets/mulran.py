import os
import re

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

from .base import RadarScan, RadarSequence

ENCODER_SIZE = 5600  # Navtech encoder ticks per revolution
HEADER_SIZE = 11     # Columns of a scan before the intensities: time (8), encoder (2), valid (1)
BLIND_RANGE = 2.5    # m, returns of the radar on its own vehicle


class MulranSequence(RadarSequence):
    """MulRan sequence converted with prepare_mulran.py (radar without Doppler)."""

    name = "mulran"

    @staticmethod
    def matches(path):
        return os.path.isfile(os.path.join(path, "mulran.yaml")) and os.path.isdir(os.path.join(path, "radar"))

    def __init__(self, path):
        super().__init__(path)
        with open(self._file("mulran.yaml")) as f:
            self.info = yaml.safe_load(f)
        self.resolution = float(self.info["radar_resolution"])
        self.stamps = np.array(sorted(int(f[:-4]) for f in os.listdir(self._file("radar")) if f.endswith(".png")),
                               dtype=np.int64)

    def _file(self, rel):
        return os.path.join(self.path, rel)

    def scan_stamps_us(self):
        return self.stamps

    def load_scan(self, i):
        stamp = int(self.stamps[i])
        img = cv2.imread(self._file(f"radar/{stamp}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError(f"Could not read {self._file(f'radar/{stamp}.png')}")
        polar = img[:, HEADER_SIZE:].astype(np.float32) / 255.0
        polar[:, :round(BLIND_RANGE / self.resolution)] = 0.0
        return RadarScan(
            stamp_us=stamp,
            times_us=img[:, :8].copy().view(np.int64).ravel(),
            azimuths=img[:, 8:10].copy().view(np.uint16).ravel() * (2.0 * np.pi / ENCODER_SIZE),
            chirps=np.full(len(img), 255, dtype=np.uint8),
            polar=polar,
            resolution=self.resolution,
        )

    def imu(self):
        T_radar_imu = np.linalg.inv(self.info["T_base_radar"]) @ np.array(self.info["T_base_imu"])
        df = pd.read_csv(self._file("imu.csv"))
        return df["time_us"].values, df[["gx", "gy", "gz"]].values @ T_radar_imu[:3, :3].T

    def gt_radar_poses(self):
        df = pd.read_csv(self._file("gt_radar_poses.csv"))
        T = np.tile(np.eye(4), (len(df), 1, 1))
        T[:, :3, :3] = Rotation.from_quat(df[["qx", "qy", "qz", "qw"]].values).as_matrix()
        T[:, :3, 3] = df[["x", "y", "z"]].values
        return df["time_us"].values, T

    def sequence_group(self):
        """The environment: DCC, KAIST, Riverside or Sejong."""
        name = re.match(r"[A-Za-z]+", self.info["sequence"])
        return name.group() if name else None
