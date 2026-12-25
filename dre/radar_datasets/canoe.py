import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import yaml

from .base import RadarScan, RadarSequence, require


def _env(name, default):
    return os.environ.get(name, default)


class CanoeSequence(RadarSequence):
    """CANOE dataset.

    The radar alternates up and down chirps from one azimuth to the next, but the scans do not
    label them (column 10 is always 255): the chirp flags are set by azimuth parity.

    Options (environment variables, defaults in brackets):
      CANOE_CHIRPS     [auto]    azimuth parity of the up-chirps (flag 0): auto (from the data, it
                                 can swap within a sequence), even, odd, or none (no Doppler)
      CANOE_GYRO       [ouster]  ouster (lidar IMU) or novatel (angular velocity of the
                                 post-processed GNSS/INS solution, i.e. of the ground truth)
      CANOE_GYRO_BIAS  [GYRO_BIAS]  bias (rad/s) subtracted from the yaw rate in the radar frame
      CANOE_CHIRP_OFFSET [-1]    range offset (bins) of the down-chirps relative to the up-chirps,
                                 removed half from each
      CANOE_AZ_OFFSET  [1.1]     angle (deg) added to the azimuths (radar yaw extrinsic correction)
      CANOE_MIN_RANGE  [2.5]     range (m) below which the scans are zeroed (vessel returns)
    """

    name = "canoe"

    # Yaw-rate bias (rad/s, radar frame) of the Ouster gyro, constant over the 2025-08-28
    # sequences; the vessel never stops, so it cannot be estimated at stops
    GYRO_BIAS = {"ouster": -2.65e-3, "novatel": 0.0}

    @staticmethod
    def matches(path):
        return all(os.path.isdir(os.path.join(path, d)) for d in ("radar", "calib", "novatel"))

    def __init__(self, path):
        super().__init__(path)
        with open(os.path.join(self.path, "calib", "radar_config.yaml")) as f:
            config = yaml.safe_load(f)
        self.gain = float(config["range_gain"])
        self.encoder_size = int(config["encoder_size"])
        self.max_range = float(config["max_range"][self.sequence_id])
        self.radar_dir = os.path.join(self.path, "radar")
        self.files = sorted(f for f in os.listdir(self.radar_dir) if f.endswith(".png"))
        self.chirp_mode = _env("CANOE_CHIRPS", "auto")
        if self.chirp_mode not in ("auto", "even", "odd", "none"):
            raise ValueError(f"CANOE_CHIRPS must be auto, even, odd or none, not {self.chirp_mode}")
        self.gyro_source = _env("CANOE_GYRO", "ouster")
        if self.gyro_source not in self.GYRO_BIAS:
            raise ValueError(f"CANOE_GYRO must be one of {list(self.GYRO_BIAS)}, not {self.gyro_source}")
        self.gyro_bias = float(_env("CANOE_GYRO_BIAS", self.GYRO_BIAS[self.gyro_source]))
        self.min_range = float(_env("CANOE_MIN_RANGE", 2.5))
        self.chirp_offset = float(_env("CANOE_CHIRP_OFFSET", -1.0))
        self.az_offset = np.radians(float(_env("CANOE_AZ_OFFSET", 1.1)))
        self._valid = None
        self._odd_up = None

    def _read(self, name):
        raw = cv2.imread(os.path.join(self.radar_dir, name), cv2.IMREAD_GRAYSCALE)
        times = raw[:, :8].copy().view(np.int64).ravel()
        encoders = raw[:, 8:10].copy().view(np.uint16).ravel()
        return raw, times, encoders

    def _complete(self, name):
        """Whether the scan is whole: scans around radar dropouts have rows left at zero."""
        raw, times, encoders = self._read(name)
        steps = np.diff(encoders.astype(np.int64))
        return bool(np.all(times > 0) and np.all(steps == steps[0]) and steps[0] > 0
                    and times[-1] - times[0] < 0.5e6)

    @property
    def valid_files(self):
        if self._valid is None:
            with ThreadPoolExecutor(max_workers=8) as pool:
                ok = list(pool.map(self._complete, self.files))
            self._valid = [f for f, k in zip(self.files, ok) if k]
        return self._valid

    def scan_stamps_us(self):
        return np.array([int(f[:-4]) for f in self.valid_files], dtype=np.int64)

    def load_scan(self, i):
        name = self.valid_files[i]
        raw, times, encoders = self._read(name)
        # Azimuth timestamps out of order (by tens of us in a few scans): fit a line
        if np.any(np.diff(times) <= 0):
            idx = np.arange(len(times))
            slope, offset = np.polyfit(idx, times.astype(np.float64) - times[0], 1)
            times = times[0] + np.round(offset + slope * idx).astype(np.int64)
        polar = raw[:, 11:].astype(np.float32) / 255.0
        resolution = self.max_range / polar.shape[1] * self.gain
        polar[:, :int(round(self.min_range / resolution))] = 0.0
        nb = polar.shape[0]
        if self.chirp_mode == "none":
            chirps = np.full(nb, 255, dtype=np.uint8)
        else:
            odd_up = self.chirp_mode == "odd" if self.chirp_mode != "auto" else bool(self.chirpParity()[i])
            chirps = np.where(np.arange(nb) % 2 == (1 if odd_up else 0), 0, 255).astype(np.uint8)
            if self.chirp_offset != 0.0:
                down = chirps == 255
                polar[down] = self._shift(polar[down], -0.5 * self.chirp_offset)
                polar[~down] = self._shift(polar[~down], 0.5 * self.chirp_offset)
        return RadarScan(
            stamp_us=int(name[:-4]),
            times_us=times,
            azimuths=encoders.astype(np.float64) / self.encoder_size * 2 * np.pi + self.az_offset,
            chirps=chirps,
            polar=polar,
            # Range = bin * resolution * gain + offset (the offset is in the DRO config)
            resolution=resolution,
        )

    # Parity change points: a swap is kept if it raises the score (bins, per-scan scores clipped
    # to +-kParityClip) by kParityPenalty
    kParityPenalty = 60.0
    kParityClip = 2.0
    kParityMaxSwaps = 4

    def _parityScore(self, name):
        """Up/down chirp range shift of the scan along the vessel's forward axis (bins): the
        Doppler shift between the even and the odd azimuths, sign-flipped with the parity."""
        raw, _, encoders = self._read(name)
        res = self.max_range / (raw.shape[1] - 11) * self.gain
        polar = raw[:, 11 + int(5 / res):11 + int(min(140.0, self.max_range - 5) / res)].astype(np.float32)
        polar = np.clip(polar - (polar.mean(1, keepdims=True) + 2 * polar.std(1, keepdims=True)), 0, None)
        az = encoders.astype(np.float64) / self.encoder_size * 2 * np.pi
        nb_sectors = polar.shape[0] // 10
        sectors = polar[:nb_sectors * 10].reshape(nb_sectors, 5, 2, -1)
        even, odd = sectors[:, :, 0], sectors[:, :, 1]
        m = 8
        cc = np.stack([np.sum(even[..., m:-m] * np.roll(odd, s, axis=-1)[..., m:-m], axis=(1, 2))
                       for s in range(-m, m + 1)], axis=1)
        energy = np.sum(even * odd, axis=(1, 2))
        j = np.argmax(cc, axis=1)
        ok = (energy > 0) & (j > 0) & (j < 2 * m)
        if ok.sum() < 6:
            return 0.0
        rows = np.arange(nb_sectors)[ok]
        c0, c1, c2 = cc[rows, j[ok] - 1], cc[rows, j[ok]], cc[rows, j[ok] + 1]
        shift = j[ok] - m + 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2)
        a = az[:nb_sectors * 10].reshape(nb_sectors, 10).mean(1)[ok]
        w = np.sqrt(energy[ok])
        X = np.stack([np.cos(a), np.sin(a), np.ones_like(a)], 1)
        coef = np.linalg.lstsq(X * w[:, None], shift * w, rcond=None)[0]
        return float(coef[:2] @ self._forward)

    def chirpParity(self):
        """(M,) bool, whether the odd azimuths are the up-chirps, per scan: the parity that has the
        vessel move forward, by segments between change points of the per-scan scores (cached)."""
        if self._odd_up is not None:
            return self._odd_up
        T_radar_boat = np.linalg.inv(self._calib("T_boat_lidar.txt") @ self._calib("T_lidar_radar.txt"))
        self._forward = T_radar_boat[:2, 0] / np.linalg.norm(T_radar_boat[:2, 0])
        stamps = self.scan_stamps_us()
        cache = os.path.join(os.path.expanduser("~/.cache/dre/canoe"), f"{self.sequence_id}_chirp_scores_v1.npz")
        scores = None
        if os.path.exists(cache):
            data = np.load(cache)
            if np.array_equal(data["stamps"], stamps):
                scores = data["scores"]
        if scores is None:
            with ThreadPoolExecutor(max_workers=8) as pool:
                scores = np.array(list(pool.map(self._parityScore, self.valid_files)))
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, stamps=stamps, scores=scores)
        # Greedy binary segmentation of the clipped scores
        x = np.clip(scores, -self.kParityClip, self.kParityClip)
        cum = np.concatenate([[0.0], np.cumsum(x)])
        cuts = [0, len(x)]
        for _ in range(self.kParityMaxSwaps):
            best = None
            for k in range(len(cuts) - 1):
                lo, hi = cuts[k], cuts[k + 1]
                if hi - lo < 3:
                    continue
                left = cum[lo + 1:hi] - cum[lo]
                right = cum[hi] - cum[lo + 1:hi]
                gain = np.abs(left) + np.abs(right) - abs(cum[hi] - cum[lo])
                p = int(np.argmax(gain))
                if best is None or gain[p] > best[0]:
                    best = (gain[p], k + 1, lo + 1 + p)
            if best is None or best[0] < self.kParityPenalty:
                break
            cuts.insert(best[1], best[2])
        odd_up = np.zeros(len(x), dtype=bool)
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            # With the odd azimuths up, the odd minus even shift is minus the forward speed
            odd_up[lo:hi] = cum[hi] - cum[lo] < 0
        self.parity_segments = [(int(lo), int(hi), bool(odd_up[lo])) for lo, hi in zip(cuts[:-1], cuts[1:])]
        self._odd_up = odd_up
        return odd_up

    @staticmethod
    def _shift(rows, shift):
        """Rows moved by shift bins towards longer ranges (linear interpolation, zero fill)."""
        src = np.arange(rows.shape[1]) - shift
        lo = np.floor(src).astype(np.int64)
        frac = (src - lo).astype(np.float32)
        padded = np.pad(rows, ((0, 0), (1, 2)))
        lo = np.clip(lo + 1, 0, rows.shape[1] + 1)
        return (1.0 - frac) * padded[:, lo] + frac * padded[:, lo + 1]

    def _calib(self, name):
        return np.loadtxt(os.path.join(self.path, "calib", name))

    def imu(self):
        if self.gyro_source == "novatel":
            # NovAtel IMU frame: x right, y forward, z up; the radar's z points down
            df = pd.read_csv(os.path.join(self.path, "novatel", "novatel_imu.csv"))
            T_radar_boat = np.linalg.inv(self._calib("T_boat_lidar.txt") @ self._calib("T_lidar_radar.txt"))
            T_boat_novatel = np.linalg.inv(self._calib("T_novatel_boat.txt"))
            R = (T_radar_boat @ T_boat_novatel)[:3, :3]
            gyro = (R @ df[["angvel_x", "angvel_y", "angvel_z"]].values.T).T
            times = df["utc_microsec"].values
            # 1 kHz to 200 Hz
            times, gyro = times[::5], gyro[::5]
        else:
            T_radar_imu = np.linalg.inv(self._calib("T_lidar_radar.txt")) @ self._calib("T_lidar_imu.txt")
            df = pd.read_csv(os.path.join(self.path, "imu", "imu.csv"))
            times = df["time"].values
            gyro = (T_radar_imu[:3, :3] @ df[["wx", "wy", "wz"]].values.T).T
        gyro = np.array(gyro, dtype=np.float64)
        gyro[:, 2] -= self.gyro_bias
        return np.asarray(times, dtype=np.int64), gyro

    def gt_radar_poses(self):
        path = os.path.join(self.path, "novatel", "radar_poses.csv")
        if not os.path.exists(path):
            return None
        odometry = require("pycanoe.utils.odometry", "requirements-canoe.txt")
        T_radar_world, times_us = odometry.read_traj_file_gt(path, np.eye(4), 2)
        return np.array(times_us, dtype=np.int64), np.linalg.inv(np.array(T_radar_world))
