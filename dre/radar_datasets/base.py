import importlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


def require(module, requirements_file):
    """Import a dataset devkit only when that dataset is used."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"{module} is missing: pip install -r {requirements_file}") from e


@dataclass
class RadarScan:
    stamp_us: int          # scan timestamp
    times_us: np.ndarray   # (N,) int64, per azimuth
    azimuths: np.ndarray   # (N,) rad
    chirps: np.ndarray     # (N,) uint8, 255 for up-chirp (all 255 without Doppler)
    polar: np.ndarray      # (N, bins) float32 in [0, 1]
    resolution: float      # m per range bin


class RadarSequence(ABC):
    """One recorded sequence of a dataset. Subclass it to support a new dataset."""

    name = None  # value of the player's --dataset option

    def __init__(self, path):
        self.path = os.path.abspath(path).rstrip("/")
        self.sequence_id = os.path.basename(self.path)

    @staticmethod
    @abstractmethod
    def matches(path):
        """True if `path` is a sequence folder of this dataset."""

    @abstractmethod
    def scan_stamps_us(self):
        """(M,) int64 timestamps of all scans, sorted."""

    @abstractmethod
    def load_scan(self, i):
        """RadarScan of scan i."""

    @abstractmethod
    def imu(self):
        """(times_us (K,), gyro (K, 3) in rad/s, expressed in the radar frame)."""

    def gt_radar_poses(self):
        """(times_us (P,), T_world_radar (P, 4, 4)), or None without ground truth.

        One pose per scan with ground truth, at the scan's timestamp (see scan_stamps_us). The
        evaluation uses all of them, and ignores the scans without one.
        """
        return None

    def sequence_group(self):
        """Label to average results over (e.g. the environment), or None."""
        return None
