#!/usr/bin/env python3
"""Convert MulRan sequences into the Boreas folder layout read by pyboreas.

The converted sequences look like pre-2022 ("old format") Boreas sequences, so they
can be replayed with `boreas_player`, batch-processed with `run_boreas_batch.py` and
evaluated with `boreas_eval.py` without changes:

    <output>/boreas-YYYY-MM-DD-HH-MM/
        radar/<t_us>.png          polar scans in the Oxford/Boreas encoding (per-azimuth
                                  timestamps and encoder angles in the first 11 columns)
        applanix/radar_poses.csv  ground-truth radar poses at each scan's timestamp
        applanix/gt_valid_interval.txt  first and last scan (us) with ground truth: MulRan's
                                  ground truth starts once the vehicle moves, but the scans
                                  from the parked start are kept (DRO estimates its gyro
                                  bias while stopped) with placeholder poses, and
                                  boreas_eval.py leaves the scans outside it out
        applanix/imu_raw.csv      Xsens IMU (the file boreas_player reads for old sequences)
        calib/*.txt               calibration files pyboreas expects
        mulran_info.yaml          source sequence and conversion details
    <output>/mulran_sequences.csv mapping Boreas-style names -> MulRan sequence names
    <output>/mulran_utm_origin.txt UTM origin subtracted from every ground-truth position

The sequence name is `boreas-` plus the local (Korea) start time of the recording, in
the Boreas naming convention: boreas_player derives the data format from the year in
the name, and the batch/eval scripts only pick up `boreas-*` folders.

Conventions, chosen to match Boreas:
  - A scan's timestamp (its file name) is the time of its middle azimuth (row 199 of
    400). With MulRan's polar_oxford_form data, the per-azimuth times are a straight-line
    fit through the embedded ray timestamps: those are host receive times of 16-ray
    packets (a +-3.6 ms sawtooth around the uniform rotation), while the fit gives each
    scan's own period and phase. With the plain polar data, which only has the scan's
    last-azimuth stamp, they are spread backwards from it with the median scan period
    (1.8 ms earlier than the fit on average).
  - Azimuths: the polar_oxford_form encoder values (9 + 14 i ticks out of 5600); the same
    is assumed for the plain polar data.
  - The radar frame is x forward, y right, z down. MulRan's radar frame is z up, so it
    is rotated by pi about x.
  - pyboreas' "lidar" frame stands for MulRan's base frame (ground below the centre of
    the rear axle, x forward, y left, z up) and its "applanix" frame for the Xsens IMU.
    The Xsens axes are aligned with the base frame (checked against the ground truth to
    about 1 deg), so only the radar extrinsic matters for boreas_player's gyro projection.
  - Calibration (see the constants below): one configuration for the whole dataset,
    from calibrate_mulran.py. Range model: range = (bin + 0.5) * RADAR_RESOLUTION +
    RADAR_OFFSET, written to calib/misc_calibrations.yaml (pyboreas would use 0.0596 m
    from the recording date; boreas_player reads radar_resolution from that file instead).
    The radar extrinsic is calib_base2radar.txt with RADAR_YAW_CORRECTION_DEG and
    RADAR_POSITION_CORRECTION applied, and the IMU stamps are shifted by IMU_TIME_SHIFT.

Inputs: a MulRan sequence folder holds the radar scans, preferably `polar_oxford_form.zip`
(or its extracted `polar_oxford_form/` folder), otherwise `polar.tar.gz`, `polar.tar` or an
extracted `polar/` folder (nested archives are fine), and the CSV files `global_pose.csv`,
`xsens_imu.csv` and `navtech_top_stamp.csv`, either extracted or inside a zip file in the
folder. The base-to-radar calibration (`calib_base2radar.txt` from the MulRan website) is
looked up in the sequence folder and its parents, or given with --calib.

Usage:
    python3 prepare_mulran.py -i /data/mulran/raw/DCC01 -o /data/mulran/boreas
    python3 prepare_mulran.py -i /data/mulran/raw -o /data/mulran/boreas   # every sequence in raw/
"""

import argparse
import csv
import datetime
import fcntl
import io
import os
import os.path as osp
import re
import shutil
import tarfile
import zipfile
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from pyboreas.utils.utils import rotToYawPitchRoll, yawPitchRollToRot

ENCODER_SIZE = 5600  # Navtech encoder ticks per revolution (pyboreas' load_radar constant)
NB_AZIMUTHS = 400
# Encoder value of the first azimuth of every MulRan scan (from the polar_oxford_form data)
AZIMUTH_ENCODER_START = 9
# Radar sources, by preference: (kind, regex on the folder or archive name)
RADAR_SOURCES = (("oxford", r"polar_oxford_form(\.zip|\.tar(\.gz)?)?$"),
                 ("polar", r"polar(\.zip|\.tar(\.gz)?)?$"))
# Azimuth whose time a Boreas scan is named after (row 199 of 400 in Boreas data)
MID_AZIMUTH = NB_AZIMUTHS // 2 - 1
# Navtech spec range resolution: 200 m over 3360 bins (also used by CFEAR)
SPEC_RADAR_RESOLUTION = 0.0595238
# Global MulRan radar calibration, one configuration for the whole dataset, estimated with
# calibrate_mulran.py on DCC01 + Riverside01 (scan pairs aligned with the ground truth; each
# sequence with its own resolution, absorbing its ground truth's scale error, which MulRan's
# GPS confirms: DCC01's ground truth is ~2% short). Range model, as in DRO:
#   range = (bin + 0.5) * RADAR_RESOLUTION + RADAR_OFFSET + k * (v . u)
# where the Doppler term k (0.0683 s, the radar's sawtooth chirp range-Doppler coupling) goes
# into DRO's config (beta_corr_fact), not into the data.
RADAR_RESOLUTION = 0.0594974  # Riverside01, whose ground truth agrees with the GPS and the spec
RADAR_OFFSET = -0.367  # m
# Radar extrinsic corrections on top of calib_base2radar.txt (x 1.50, y -0.04 m, yaw 0.9 deg),
# with the polar_oxford_form azimuths: the radar sits 0.28 m further back, nearly aligned
RADAR_YAW_CORRECTION_DEG = -0.760  # about the base's vertical, counter-clockwise
RADAR_POSITION_CORRECTION = (-0.277, 0.008)  # m, base x and y
# Time shift added to the Xsens IMU timestamps to align them with the radar's: the IMU
# stamps a motion 7.4 ms (DCC01) / 9.2 ms (Riverside01) later than the radar, from the yaw
# changes between scans of DRO run without gyro vs the integrated gyro
IMU_TIME_SHIFT = -0.0083  # s
LOCAL_TZ = ZoneInfo("Asia/Seoul")
REQUIRED_CSVS = ("global_pose.csv", "xsens_imu.csv")
# Half-width of the central differences used for the ground-truth velocities (s)
VEL_HALF_WINDOW = 0.05
# Ground-truth gaps longer than this are reported (the poses are interpolated across them)
GT_GAP_WARN = 0.1

# Boreas radar frame (x forward, y right, z down) expressed in MulRan's radar frame (z up)
T_MULRAN_RADAR_BOREAS_RADAR = np.diag([1.0, -1.0, -1.0, 1.0])
# Xsens IMU pose in the base frame. Only the rotation is used downstream (to project the
# gyro), and it is identity to within the ~1 deg a fit against the ground truth resolves.
T_BASE_IMU = np.eye(4)


# ----------------------------------------------------------------------------- inputs

def is_sequence_dir(path):
    if not osp.isdir(path):
        return False
    files = os.listdir(path)
    has_csv = (any(f.endswith(".zip") and not f.startswith("polar") for f in files)
               or all(f in files for f in REQUIRED_CSVS))
    return find_radar_source(path) is not None and has_csv


def find_radar_source(seq_dir):
    """(kind, path) of the preferred radar data in seq_dir, None if there is none."""
    files = sorted(os.listdir(seq_dir))
    for kind, pattern in RADAR_SOURCES:
        for f in files:
            if re.match(pattern, f):
                return kind, osp.join(seq_dir, f)
    return None


def find_sequences(inputs):
    seqs = []
    for path in inputs:
        path = osp.abspath(path)
        if is_sequence_dir(path):
            seqs.append(path)
        elif osp.isdir(path):
            subs = sorted(osp.join(path, d) for d in os.listdir(path))
            seqs += [d for d in subs if is_sequence_dir(d)]
        else:
            raise SystemExit(f"Input {path} is not a folder.")
    if not seqs:
        raise SystemExit(f"No MulRan sequence found in {inputs}.")
    return seqs


def read_csv_bytes(seq_dir, name):
    """Returns the content of `name`, extracted somewhere under seq_dir or inside a zip there."""
    for root, _, files in os.walk(seq_dir):
        if name in files:
            with open(osp.join(root, name), "rb") as f:
                return f.read()
    for root, _, files in os.walk(seq_dir):
        for zf in sorted(f for f in files if f.endswith(".zip")):
            with zipfile.ZipFile(osp.join(root, zf)) as z:
                for member in z.namelist():
                    if osp.basename(member) == name:
                        return z.read(member)
    return None


def load_csv(seq_dir, name, required=True, dtype=np.float64):
    content = read_csv_bytes(seq_dir, name)
    if content is None:
        if required:
            raise SystemExit(f"{name} not found in {seq_dir} (nor in a zip file there).")
        return None
    return np.loadtxt(io.BytesIO(content), delimiter=",", ndmin=2, dtype=dtype)


def iter_tar_pngs(fileobj=None, path=None):
    """Streams (stamp_ns, png bytes) out of a tar archive, descending into nested archives."""
    with tarfile.open(name=path, fileobj=fileobj, mode="r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = osp.basename(member.name)
            if name.endswith(".png"):
                yield int(osp.splitext(name)[0]), tar.extractfile(member).read()
            elif re.search(r"\.tar(\.gz)?$|\.tgz$", name):
                yield from iter_tar_pngs(fileobj=tar.extractfile(member))


def iter_radar_pngs(seq_dir):
    """Streams (stamp_ns, png bytes) of the preferred radar source of seq_dir."""
    _, path = find_radar_source(seq_dir)
    if osp.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".png"):
                with open(osp.join(path, name), "rb") as f:
                    yield int(osp.splitext(name)[0]), f.read()
    elif path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for member in sorted(m for m in z.namelist() if m.endswith(".png")):
                yield int(osp.splitext(osp.basename(member))[0]), z.read(member)
    else:
        yield from iter_tar_pngs(path=path)


def find_calib(seq_dir, calib_path):
    if calib_path:
        return calib_path
    d = seq_dir
    while True:
        candidate = osp.join(d, "calib_base2radar.txt")
        if osp.exists(candidate):
            return candidate
        if osp.dirname(d) == d:
            raise SystemExit(f"calib_base2radar.txt not found above {seq_dir}; pass --calib.")
        d = osp.dirname(d)


def load_base_radar(path):
    """Parses MulRan's calib_base2radar.txt (x, y, z in m then roll, pitch, yaw in deg)."""
    with open(path) as f:
        values = [float(v) for v in re.findall(r"^\s*[xyzrp]\s*:\s*([-+0-9.eE]+)", f.read(), re.M)]
    if len(values) != 6:
        raise SystemExit(f"Could not parse x, y, z, roll, pitch, yaw from {path}.")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYX", values[5:2:-1], degrees=True).as_matrix()
    T[:3, 3] = values[:3]
    return T


# ----------------------------------------------------------------------- ground truth

class GroundTruth:
    """Interpolates MulRan's base-frame ground truth (100 Hz, UTM) at arbitrary times."""

    def __init__(self, global_pose):
        t = global_pose[:, 0] * 1e-9
        keep = np.concatenate([[True], np.diff(t) > 0])  # Slerp needs increasing times
        t, mats = t[keep], global_pose[keep, 1:].reshape(-1, 3, 4)
        self.t = t
        self.pos = mats[:, :, 3]
        self.slerp = Slerp(t, Rotation.from_matrix(mats[:, :, :3]))

    def covers(self, t):
        return (t >= self.t[0] + VEL_HALF_WINDOW) & (t <= self.t[-1] - VEL_HALF_WINDOW)

    def poses(self, t):
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = self.slerp(t).as_matrix()
        for k in range(3):
            T[:, k, 3] = np.interp(t, self.t, self.pos[:, k])
        return T

    def gaps(self, t_start, t_end):
        """(duration s, translation m, rotation deg) across the gaps longer than GT_GAP_WARN.

        MulRan's ground truth pauses while the vehicle is stopped, so most gaps come with
        no motion at all and interpolating across them is exact.
        """
        dt = np.diff(self.t)
        idx = np.where((dt > GT_GAP_WARN) & (self.t[1:] > t_start) & (self.t[:-1] < t_end))[0]
        trans = np.linalg.norm(self.pos[idx + 1] - self.pos[idx], axis=1)
        rot = np.degrees(np.linalg.norm(
            (self.slerp(self.t[idx]).inv() * self.slerp(self.t[idx + 1])).as_rotvec(), axis=1))
        return np.stack([dt[idx], trans, rot], axis=1)


def sensor_states(gt, t, T_base_sensor, origin):
    """Boreas pose rows (see radar_poses.csv) of a sensor rigidly attached to the base."""
    T = gt.poses(t) @ T_base_sensor
    T_prev = gt.poses(t - VEL_HALF_WINDOW) @ T_base_sensor
    T_next = gt.poses(t + VEL_HALF_WINDOW) @ T_base_sensor
    vel = (T_next[:, :3, 3] - T_prev[:, :3, 3]) / (2 * VEL_HALF_WINDOW)  # in the world frame
    dR = np.einsum("nji,njk->nik", T_prev[:, :3, :3], T_next[:, :3, :3])
    angvel = Rotation.from_matrix(dR).as_rotvec() / (2 * VEL_HALF_WINDOW)  # in the sensor frame

    rows = []
    for i in range(len(t)):
        yaw, pitch, roll = rotToYawPitchRoll(T[i, :3, :3])
        assert np.allclose(yawPitchRollToRot(yaw, pitch, roll), T[i, :3, :3], atol=1e-6)
        p = T[i, :3, 3] - origin
        rows.append([*p, *vel[i], roll, pitch, yaw, angvel[i, 2], angvel[i, 1], angvel[i, 0]])
    return rows


# ------------------------------------------------------------------------------ radar

def to_boreas_polar(png, kind, stamp_last_ns, az_period_ns):
    """MulRan scan -> Boreas encoding (azimuth x (11 + range), timestamps in us).

    kind "polar": MulRan polar image (range x azimuth), stamped at its last azimuth.
    kind "oxford": MulRan polar_oxford_form image (azimuth x (11 + range)), with
    per-azimuth host receive timestamps in ns, replaced by a straight-line fit.
    Returns the image and the per-azimuth timestamps (us).
    """
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    rays = np.arange(NB_AZIMUTHS)
    if kind == "oxford":
        if img is None or img.shape[0] != NB_AZIMUTHS or img.shape[1] <= 11:
            raise ValueError(f"expected a {NB_AZIMUTHS} x (11 + range bins) polar_oxford_form "
                             f"image, got {None if img is None else img.shape}")
        stamps_ns = img[:, :8].copy().view(np.int64).ravel().astype(np.float64)
        slope, intercept = np.polyfit(rays, stamps_ns, 1)
        stamps_ns = slope * rays + intercept
        encoder = img[:, 8:10].copy().view(np.uint16).ravel()
        fft = img[:, 11:]
    else:
        if img is None or img.shape[1] != NB_AZIMUTHS:
            raise ValueError(f"expected a (range bins x {NB_AZIMUTHS}) polar image, got "
                             f"{None if img is None else img.shape}")
        stamps_ns = stamp_last_ns - (NB_AZIMUTHS - 1 - rays) * az_period_ns
        encoder = AZIMUTH_ENCODER_START + rays * (ENCODER_SIZE // NB_AZIMUTHS)
        fft = img.T
    stamps_us = np.round(stamps_ns * 1e-3).astype(np.int64)

    out = np.empty((NB_AZIMUTHS, 11 + fft.shape[1]), dtype=np.uint8)
    out[:, :8] = stamps_us.reshape(-1, 1).view(np.uint8)
    out[:, 8:10] = encoder.astype(np.uint16).reshape(-1, 1).view(np.uint8)
    out[:, 10] = 255  # valid azimuth
    out[:, 11:] = fft
    return out, stamps_us


# ---------------------------------------------------------------------------- outputs

def load_or_create_origin(output_root, first_position):
    path = osp.join(output_root, "mulran_utm_origin.txt")
    if osp.exists(path):
        return np.loadtxt(path).reshape(3)
    origin = np.round(first_position)
    np.savetxt(path, origin.reshape(1, 3), fmt="%.3f",
               header="UTM origin (easting northing altitude, m) subtracted from the ground truth")
    return origin


def record_sequence_name(output_root, seq_id, mulran_name):
    path = osp.join(output_root, "mulran_sequences.csv")
    # Locked: several conversions can run in parallel into the same output folder
    with open(osp.join(output_root, ".mulran_sequences.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = {}
        if osp.exists(path):
            with open(path) as f:
                entries = {row["boreas_name"]: row["mulran_name"] for row in csv.DictReader(f)}
        entries[seq_id] = mulran_name
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["boreas_name", "mulran_name"])
            writer.writerows(sorted(entries.items()))


def write_calib(calib_dir, T_base_radar_boreas):
    os.makedirs(calib_dir, exist_ok=True)
    files = {
        # pyboreas' "lidar" frame is MulRan's base frame and "applanix" the Xsens IMU
        "T_radar_lidar.txt": np.linalg.inv(T_base_radar_boreas),
        "T_applanix_lidar.txt": np.linalg.inv(T_BASE_IMU),
        # No camera in MulRan: placeholders, pyboreas requires these files
        "T_camera_lidar.txt": np.eye(4),
        "P_camera.txt": np.eye(4),
        # Not read by pyboreas: radar pose in the base (rear axle) frame, i.e. DRO's
        # estimation.T_axle_radar
        "T_axle_radar.txt": T_base_radar_boreas,
    }
    for name, T in files.items():
        np.savetxt(osp.join(calib_dir, name), T, fmt="%.9f")


def write_misc_calib(calib_dir):
    # radar_offset is read by pyboreas' Calib, radar_resolution by boreas_player
    with open(osp.join(calib_dir, "misc_calibrations.yaml"), "w") as f:
        f.write(f"radar_resolution: {RADAR_RESOLUTION} # meters per range bin\n"
                f"radar_offset: {RADAR_OFFSET} # meters, range = (bin + 0.5) * resolution + offset\n")


def calibrated_base_radar(T_base_radar):
    """Radar pose in the base frame with Boreas radar axes and the global calibration's
    corrections (yaw about the base's vertical through the radar, then x/y position)."""
    T = T_base_radar @ T_MULRAN_RADAR_BOREAS_RADAR
    yaw = np.radians(RADAR_YAW_CORRECTION_DEG)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
    T[:2, 3] += RADAR_POSITION_CORRECTION
    return T


def convert_sequence(seq_dir, output_root, calib_path, name=None, overwrite=False):
    mulran_name = osp.basename(seq_dir.rstrip("/"))
    print(f"=== {mulran_name} ({seq_dir})")

    global_pose = load_csv(seq_dir, "global_pose.csv")
    imu = load_csv(seq_dir, "xsens_imu.csv")
    # Integers: the stamps (ns) have to match the scans' file names exactly
    radar_stamps = load_csv(seq_dir, "navtech_top_stamp.csv", required=False, dtype=np.int64)
    if imu.shape[1] < 14:
        raise SystemExit(f"xsens_imu.csv of {mulran_name} has no gyro/accelerometer columns.")
    gt = GroundTruth(global_pose)

    if radar_stamps is None:
        print("  navtech_top_stamp.csv not found, listing the radar scans to get their timing")
        radar_stamps = np.array([s for s, _ in iter_radar_pngs(seq_dir)], dtype=np.int64)
    radar_stamps = np.sort(radar_stamps.ravel())
    scan_period_ns = float(np.median(np.diff(radar_stamps)))

    calib_path = find_calib(seq_dir, calib_path)
    T_base_radar = load_base_radar(calib_path)
    mid_offset_s = (NB_AZIMUTHS - 1 - MID_AZIMUTH) * scan_period_ns / NB_AZIMUTHS * 1e-9
    mid_times = radar_stamps * 1e-9 - mid_offset_s
    if not gt.covers(mid_times).any():
        raise SystemExit(f"The ground truth of {mulran_name} doesn't overlap its radar scans.")

    seq_id = name or "boreas-" + datetime.datetime.fromtimestamp(
        mid_times[0], LOCAL_TZ).strftime("%Y-%m-%d-%H-%M")
    seq_out = osp.join(output_root, seq_id)
    if osp.exists(seq_out):
        if not overwrite:
            print(f"  {seq_out} already exists, skipping (use --overwrite to redo it)")
            return seq_id
        shutil.rmtree(seq_out)
    radar_dir = osp.join(seq_out, "radar")
    applanix_dir = osp.join(seq_out, "applanix")
    os.makedirs(radar_dir)
    os.makedirs(applanix_dir)

    # Radar pose in the base frame (Boreas radar axes), with the global calibration's
    # corrections: rotated about the base's vertical through the radar, then moved
    T_base_radar_boreas = calibrated_base_radar(T_base_radar)
    origin = load_or_create_origin(output_root, gt.pos[0])
    record_sequence_name(output_root, seq_id, mulran_name)
    write_calib(osp.join(seq_out, "calib"), T_base_radar_boreas)
    write_misc_calib(osp.join(seq_out, "calib"))

    # IMU, raw Xsens measurements in its own ("applanix") frame, time in seconds, shifted
    # onto the radar's clock
    shift_us = int(round(IMU_TIME_SHIFT * 1e6))
    with open(osp.join(applanix_dir, "imu_raw.csv"), "w") as f:
        f.write("GPSTime,angvel_z,angvel_y,angvel_x,accelz,accely,accelx\n")
        for row in imu:
            f.write(f"{(int(row[0]) // 1000 + shift_us) * 1e-6:.6f},{row[10]:.9g},{row[9]:.9g},"
                    f"{row[8]:.9g},{row[13]:.9g},{row[12]:.9g},{row[11]:.9g}\n")

    # Radar scans, all of them: the ground truth only starts once the vehicle moves, and
    # the scans before it (vehicle parked) are what DRO's gyro bias estimation needs
    radar_kind, radar_path = find_radar_source(seq_dir)
    print(f"  radar scans from {osp.basename(radar_path)}")
    frame_times_us = []
    nb_written = 0
    for stamp_ns, png in iter_radar_pngs(seq_dir):
        try:
            img, stamps_us = to_boreas_polar(png, radar_kind, stamp_ns, scan_period_ns / NB_AZIMUTHS)
        except ValueError as e:
            raise SystemExit(f"Unexpected radar image {stamp_ns}.png in {mulran_name}: {e}.")
        frame_us = int(stamps_us[MID_AZIMUTH])
        cv2.imwrite(osp.join(radar_dir, f"{frame_us}.png"), img)
        frame_times_us.append(frame_us)
        nb_written += 1
        if nb_written % 500 == 0:
            print(f"  {nb_written}/{len(radar_stamps)} radar scans")
    if radar_kind == "polar" and nb_written != len(radar_stamps):
        print(f"  WARNING: {len(radar_stamps) - nb_written} radar scans listed in "
              "navtech_top_stamp.csv were not found in the radar archive")

    # Ground-truth radar poses at the scans' (middle azimuth) timestamps. Every scan needs
    # a row (pyboreas only loads the scans listed in radar_poses.csv): the scans outside
    # the ground truth get a placeholder (the nearest ground-truth pose, zero velocity),
    # and the interval with ground truth is written to gt_valid_interval.txt, which
    # boreas_eval.py uses to leave them out of the evaluation.
    frame_times_us = np.sort(np.array(frame_times_us, dtype=np.int64))
    has_gt = gt.covers(frame_times_us * 1e-6)
    gt_idx = np.where(has_gt)[0]
    if not np.all(has_gt[gt_idx[0]:gt_idx[-1] + 1]):
        raise SystemExit(f"Unexpected hole in the ground-truth coverage of {mulran_name}.")

    gt_rows = sensor_states(gt, frame_times_us[has_gt] * 1e-6, T_base_radar_boreas, origin)
    rows = []
    for i in range(len(frame_times_us)):
        if has_gt[i]:
            rows.append(gt_rows[i - gt_idx[0]])
        else:
            nearest = gt_rows[0] if i < gt_idx[0] else gt_rows[-1]
            rows.append(nearest[:3] + [0.0] * 3 + nearest[6:9] + [0.0] * 3)
    with open(osp.join(applanix_dir, "radar_poses.csv"), "w") as f:
        f.write("GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up,"
                "roll,pitch,heading,angvel_z,angvel_y,angvel_x\n")
        for t_us, row in zip(frame_times_us, rows):
            f.write(f"{t_us}," + ",".join(f"{v:.12g}" for v in row) + "\n")
    gt_interval = (int(frame_times_us[gt_idx[0]]), int(frame_times_us[gt_idx[-1]]))
    with open(osp.join(applanix_dir, "gt_valid_interval.txt"), "w") as f:
        f.write("# First and last radar scan (us) with ground truth; the poses of the scans "
                "outside are placeholders\n")
        f.write(f"{gt_interval[0]} {gt_interval[1]}\n")
    nb_before, nb_after = int(gt_idx[0]), int(len(frame_times_us) - 1 - gt_idx[-1])

    gaps = gt.gaps(frame_times_us[0] * 1e-6, frame_times_us[-1] * 1e-6)
    info = {
        "mulran_sequence": mulran_name,
        "source": seq_dir,
        "calibration": osp.abspath(calib_path),
        "radar_source": osp.basename(radar_path),
        "radar_scans": int(nb_written),
        "radar_scans_before_ground_truth": nb_before,
        "radar_scans_after_ground_truth": nb_after,
        "ground_truth_interval_us": list(gt_interval),
        "radar_resolution": RADAR_RESOLUTION,
        "radar_offset": RADAR_OFFSET,
        "radar_yaw_correction_deg": RADAR_YAW_CORRECTION_DEG,
        "radar_position_correction_m": list(RADAR_POSITION_CORRECTION),
        "imu_time_shift_s": IMU_TIME_SHIFT,
        "scan_period_s": scan_period_ns * 1e-9,
        "utm_origin": origin.tolist(),
        "ground_truth_gaps_over_0.1s": [
            {"duration_s": round(float(d), 3), "translation_m": round(float(tr), 3),
             "rotation_deg": round(float(r), 3)} for d, tr, r in gaps],
        "T_axle_radar": T_base_radar_boreas.round(9).tolist(),
    }
    with open(osp.join(seq_out, "mulran_info.yaml"), "w") as f:
        yaml.safe_dump(info, f, sort_keys=False, default_flow_style=None)

    print(f"  -> {seq_out}: {nb_written} radar scans ({nb_before} before and {nb_after} after "
          f"the ground truth, left out of the evaluation), {len(imu)} IMU samples")
    if len(gaps):
        stopped = gaps[:, 1] < 0.05
        print(f"  ground truth: {len(gaps)} gaps over {GT_GAP_WARN}s (longest "
              f"{gaps[:, 0].max():.2f}s), {stopped.sum()} of them while stopped; poses are "
              "interpolated across them")
        # A long gap with motion can't be interpolated reliably (a short one at speed is fine)
        for d, tr, r in gaps[(gaps[:, 0] > 1.0) & ~stopped]:
            print(f"  WARNING: {d:.1f}s ground-truth gap with {tr:.1f}m / {r:.1f}deg of motion, "
                  "the interpolated poses in it are unreliable")
    return seq_id


def main():
    parser = argparse.ArgumentParser(
        description="Convert MulRan sequences into the Boreas layout read by pyboreas.")
    parser.add_argument("-i", "--input", nargs="+", required=True,
                        help="MulRan sequence folder(s), or folder(s) containing them")
    parser.add_argument("-o", "--output", required=True,
                        help="Output root folder (the Boreas 'data folder')")
    parser.add_argument("-c", "--calib", default=None,
                        help="MulRan calib_base2radar.txt (default: looked up in the sequence "
                             "folder and its parents)")
    parser.add_argument("-n", "--name", default=None,
                        help="Output sequence name (single input only; must start with "
                             "'boreas-YYYY' for boreas_player and the batch/eval scripts)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Redo sequences already present in the output folder")
    args = parser.parse_args()

    seqs = find_sequences(args.input)
    if args.name and len(seqs) > 1:
        raise SystemExit("--name can only be used with a single sequence.")
    os.makedirs(args.output, exist_ok=True)
    done = [(osp.basename(s), convert_sequence(s, args.output, args.calib, args.name, args.overwrite))
            for s in seqs]
    print("\nConverted sequences:")
    for mulran_name, seq_id in done:
        print(f"  {mulran_name} -> {seq_id}")


if __name__ == "__main__":
    main()
