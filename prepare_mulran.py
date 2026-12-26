#!/usr/bin/env python3
"""Convert MulRan sequences into the folders read by the `mulran` dataset adapter
(dre/radar_datasets/mulran.py), for `dataset_player`, `run_batch.py` and `evaluate.py`.

    <output>/<sequence>/          same name as the MulRan sequence, e.g. KAIST01
        radar/<t_us>.png          polar scans in the Oxford encoding (azimuth x (11 + range)):
                                  per-azimuth timestamp (us, int64), encoder angle (uint16),
                                  255, then the intensities
        gt_radar_poses.csv        ground-truth radar poses, at the timestamp of every scan
                                  covered by MulRan's ground truth:
                                  time_us, x, y, z (UTM, m), qx, qy, qz, qw
        imu.csv                   Xsens gyro (rad/s) and accelerometer (m/s^2) in the IMU
                                  frame: time_us, gx, gy, gz, ax, ay, az
        mulran.yaml               calibration, source sequence and conversion details

Conventions:
  - A scan's timestamp (its file name) is the time of its middle azimuth (row 199 of
    400). With MulRan's polar_oxford_form data, the per-azimuth times are a straight-line
    fit through the embedded ray timestamps: those are host receive times of 16-ray
    packets (a +-3.6 ms sawtooth around the uniform rotation), while the fit gives each
    scan's own period and phase. With the plain polar data, which only has the scan's
    last-azimuth stamp, they are spread backwards from it with the median scan period
    (1.8 ms earlier than the fit on average).
  - Azimuths: the polar_oxford_form encoder values (e0 + 14 i ticks out of 5600, e0 being 1, 3,
    7 or 9 depending on the recording day). The plain polar data doesn't have them, and e0 = 9
    is assumed. This is probably not exact for KAIST01, only available in that format: its
    fitted radar yaw is 0.27 deg away from the other sequences' (about 4 ticks).
  - The radar frame is x forward, y right, z down. MulRan's radar frame is z up, so it
    is rotated by pi about x.
  - The base frame is MulRan's (ground below the centre of the rear axle, x forward,
    y left, z up). The Xsens axes are aligned with it (checked against the ground truth to
    about 1 deg).
  - Calibration (see the constants below): one configuration for the whole dataset,
    from calibrate_mulran.py. Range model: range = (bin + 0.5) * RADAR_RESOLUTION +
    RADAR_OFFSET (the offset is in the DRO config). The radar extrinsic is
    calib_base2radar.txt with RADAR_YAW_CORRECTION_DEG and RADAR_POSITION_CORRECTION
    applied, and the IMU stamps are shifted by IMU_TIME_SHIFT.

All the scans are converted, but MulRan's ground truth doesn't cover the first seconds of the
recordings (nor the very end of some): these scans have no pose in gt_radar_poses.csv, and the
evaluation ignores them.

Inputs: a MulRan sequence folder holds the radar scans, preferably `polar_oxford_form.zip`
(or its extracted `polar_oxford_form/` folder), otherwise `polar.tar.gz`, `polar.tar` or an
extracted `polar/` folder (nested archives are fine), and the CSV files `global_pose.csv`,
`xsens_imu.csv` and `navtech_top_stamp.csv`, either extracted or inside a zip file in the
folder. The base-to-radar calibration (`calib_base2radar.txt` from the MulRan website) is
looked up in the sequence folder and its parents, or given with --calib.

Usage:
    python3 prepare_mulran.py -i /data/mulran/raw/DCC01 -o /data/mulran/converted
    python3 prepare_mulran.py -i /data/mulran/raw -o /data/mulran/converted   # every sequence in raw/
"""

import argparse
import io
import os
import os.path as osp
import re
import shutil
import tarfile
import zipfile

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

ENCODER_SIZE = 5600  # Navtech encoder ticks per revolution
NB_AZIMUTHS = 400
# Encoder value of the first azimuth assumed for the plain polar data (see the header)
AZIMUTH_ENCODER_START = 9
# Radar sources, by preference: (kind, regex on the folder or archive name)
RADAR_SOURCES = (("oxford", r"polar_oxford_form(\.zip|\.tar(\.gz)?)?$"),
                 ("polar", r"polar(\.zip|\.tar(\.gz)?)?$"))
# Azimuth whose time a scan is named after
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
REQUIRED_CSVS = ("global_pose.csv", "xsens_imu.csv")
# Ground-truth gaps longer than this are reported (the poses are interpolated across them)
GT_GAP_WARN = 0.1

# DRO's radar frame (x forward, y right, z down) expressed in MulRan's radar frame (z up)
T_MULRAN_RADAR_RADAR = np.diag([1.0, -1.0, -1.0, 1.0])
# Xsens IMU pose in the base frame: identity to within the ~1 deg a fit against the ground
# truth resolves. Only the rotation is used.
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
        return (t >= self.t[0]) & (t <= self.t[-1])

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


# ------------------------------------------------------------------------------ radar

def to_oxford_polar(png, kind, stamp_last_ns, az_period_ns):
    """MulRan scan -> Oxford encoding (azimuth x (11 + range), timestamps in us).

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

def calibrated_base_radar(T_base_radar):
    """Radar pose in the base frame (radar z down) with the global calibration's
    corrections (yaw about the base's vertical through the radar, then x/y position)."""
    T = T_base_radar @ T_MULRAN_RADAR_RADAR
    yaw = np.radians(RADAR_YAW_CORRECTION_DEG)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
    T[:2, 3] += RADAR_POSITION_CORRECTION
    return T


def write_csv(path, header, times_us, values, fmt):
    with open(path, "w") as f:
        f.write(header + "\n")
        for t_us, row in zip(times_us, values):
            f.write(f"{t_us}," + ",".join(m % v for m, v in zip(fmt, row)) + "\n")


def convert_sequence(seq_dir, output_root, calib_path, overwrite=False):
    name = osp.basename(seq_dir.rstrip("/"))
    print(f"=== {name} ({seq_dir})")
    seq_out = osp.join(output_root, name)
    if osp.exists(seq_out):
        if not overwrite:
            print(f"  {seq_out} already exists, skipping (use --overwrite to redo it)")
            return
        if not osp.exists(osp.join(seq_out, "mulran.yaml")):
            raise SystemExit(f"{seq_out} is not a converted sequence, not overwriting it.")

    gt = GroundTruth(load_csv(seq_dir, "global_pose.csv"))
    imu = load_csv(seq_dir, "xsens_imu.csv")
    if imu.shape[1] < 14:
        raise SystemExit(f"xsens_imu.csv of {name} has no gyro/accelerometer columns.")
    # Integers: the stamps (ns) have to match the scans' file names exactly
    radar_stamps = load_csv(seq_dir, "navtech_top_stamp.csv", required=False, dtype=np.int64)
    if radar_stamps is None:
        print("  navtech_top_stamp.csv not found, listing the radar scans to get their timing")
        radar_stamps = np.array([s for s, _ in iter_radar_pngs(seq_dir)], dtype=np.int64)
    radar_stamps = np.sort(radar_stamps.ravel())
    scan_period_ns = float(np.median(np.diff(radar_stamps)))
    if not gt.covers(radar_stamps * 1e-9).any():
        raise SystemExit(f"The ground truth of {name} doesn't overlap its radar scans.")

    # Xsens measurements in the IMU frame, shifted onto the radar's clock
    imu_us = imu[:, 0].astype(np.int64) // 1000 + int(round(IMU_TIME_SHIFT * 1e6))
    gyro, acc = imu[:, 8:11], imu[:, 11:14]

    # Renamed once complete, so that an interrupted conversion isn't taken for a sequence
    tmp_out = seq_out + ".tmp"
    if osp.exists(tmp_out):
        shutil.rmtree(tmp_out)
    radar_dir = osp.join(tmp_out, "radar")
    os.makedirs(radar_dir)
    write_csv(osp.join(tmp_out, "imu.csv"), "time_us,gx,gy,gz,ax,ay,az", imu_us,
              np.concatenate([gyro, acc], 1), ["%.9g"] * 6)

    radar_kind, radar_path = find_radar_source(seq_dir)
    print(f"  radar scans from {osp.basename(radar_path)}")
    frame_times_us = []
    for stamp_ns, png in iter_radar_pngs(seq_dir):
        try:
            img, stamps_us = to_oxford_polar(png, radar_kind, stamp_ns, scan_period_ns / NB_AZIMUTHS)
        except ValueError as e:
            raise SystemExit(f"Unexpected radar image {stamp_ns}.png in {name}: {e}.")
        frame_us = int(stamps_us[MID_AZIMUTH])
        cv2.imwrite(osp.join(radar_dir, f"{frame_us}.png"), img)
        frame_times_us.append(frame_us)
        if len(frame_times_us) % 500 == 0:
            print(f"  {len(frame_times_us)}/{len(radar_stamps)} radar scans")
    if radar_kind == "polar" and len(frame_times_us) != len(radar_stamps):
        print(f"  WARNING: {len(radar_stamps) - len(frame_times_us)} radar scans listed in "
              "navtech_top_stamp.csv were not found in the radar archive")

    # Radar poses of the scans covered by the ground truth
    calib_path = find_calib(seq_dir, calib_path)
    T_base_radar = calibrated_base_radar(load_base_radar(calib_path))
    frame_times_us = np.sort(np.array(frame_times_us, dtype=np.int64))
    frame_times = frame_times_us * 1e-6
    covered = gt.covers(frame_times)
    T = gt.poses(frame_times[covered]) @ T_base_radar
    write_csv(osp.join(tmp_out, "gt_radar_poses.csv"), "time_us,x,y,z,qx,qy,qz,qw",
              frame_times_us[covered],
              np.concatenate([T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_quat()], 1),
              ["%.6f"] * 3 + ["%.12f"] * 4)
    nb_before, nb_after = int((frame_times < gt.t[0]).sum()), int((frame_times > gt.t[-1]).sum())

    gaps = gt.gaps(frame_times[0], frame_times[-1])
    info = {
        "sequence": name,
        "radar_resolution": RADAR_RESOLUTION,
        "radar_offset": RADAR_OFFSET,
        # Radar pose in the base (rear axle) frame: DRO's estimation.T_axle_radar
        "T_base_radar": T_base_radar.round(9).tolist(),
        "T_base_imu": T_BASE_IMU.tolist(),
        "conversion": {
            "source": seq_dir,
            "calibration": osp.abspath(calib_path),
            "radar_source": osp.basename(radar_path),
            "radar_yaw_correction_deg": RADAR_YAW_CORRECTION_DEG,
            "radar_position_correction_m": list(RADAR_POSITION_CORRECTION),
            "imu_time_shift_s": IMU_TIME_SHIFT,
            "scan_period_s": scan_period_ns * 1e-9,
            "radar_scans": len(frame_times_us),
        },
        "ground_truth": {
            "scans_covered": int(covered.sum()),
            "scans_before": nb_before,
            "scans_after": nb_after,
            "gaps_over_0.1s": [
                {"duration_s": round(float(d), 3), "translation_m": round(float(tr), 3),
                 "rotation_deg": round(float(r), 3)} for d, tr, r in gaps],
        },
    }
    with open(osp.join(tmp_out, "mulran.yaml"), "w") as f:
        yaml.safe_dump(info, f, sort_keys=False, default_flow_style=None)
    if osp.exists(seq_out):
        shutil.rmtree(seq_out)
    os.rename(tmp_out, seq_out)

    print(f"  -> {seq_out}: {len(frame_times_us)} radar scans, {len(imu)} IMU samples")
    print(f"  ground truth for {covered.sum()} scans ({nb_before} scans before it, {nb_after} after)")
    if len(gaps):
        still = gaps[:, 1] < 0.05
        print(f"  ground truth: {len(gaps)} gaps over {GT_GAP_WARN}s (longest "
              f"{gaps[:, 0].max():.2f}s), {still.sum()} of them while stopped; poses are "
              "interpolated across them")
        # A long gap with motion can't be interpolated reliably (a short one at speed is fine)
        for d, tr, r in gaps[(gaps[:, 0] > 1.0) & ~still]:
            print(f"  WARNING: {d:.1f}s ground-truth gap with {tr:.1f}m / {r:.1f}deg of motion, "
                  "the interpolated poses in it are unreliable")


def main():
    parser = argparse.ArgumentParser(
        description="Convert MulRan sequences for the mulran dataset adapter.")
    parser.add_argument("-i", "--input", nargs="+", required=True,
                        help="MulRan sequence folder(s), or folder(s) containing them")
    parser.add_argument("-o", "--output", required=True,
                        help="Output folder, one subfolder per sequence")
    parser.add_argument("-c", "--calib", default=None,
                        help="MulRan calib_base2radar.txt (default: looked up in the sequence "
                             "folder and its parents)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Redo sequences already present in the output folder")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    for seq_dir in find_sequences(args.input):
        convert_sequence(seq_dir, args.output, args.calib, args.overwrite)


if __name__ == "__main__":
    main()
