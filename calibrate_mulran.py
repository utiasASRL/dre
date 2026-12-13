#!/usr/bin/env python3
"""Calibrates MulRan's radar against the ground truth, jointly over several sequences.

Run on sequences converted with prepare_mulran.py (their radar scans carry the per-azimuth
timestamps and encoder angles); the ground truth and the base-to-radar calibration are read
from the raw MulRan folders. Estimated, all shared by the given sequences:

  res        range resolution (m per bin)
  yaw        radar yaw correction about the base's vertical (deg, counter-clockwise),
             on top of calib_base2radar.txt
  tx, ty     radar position correction in the base frame (m)
  dt         time shift (s) to add to the radar timestamps to match the ground truth
  offset     range offset (m), range = (bin + 0.5) * res + offset (prepare_mulran's value
             when not estimated)
  doppler    Doppler range coefficient k (s), in DRO's model:
             range = (bin + 0.5) * res + offset + k * (v . u), v the radar velocity and u
             the ray direction; DRO applies k = beta_corr_fact * (ft + del_f / 2) / (del_f * meas_freq)

Method: strong returns of scan pairs (1 to 3 s apart, vehicle moving) are placed in the
world with the ground-truth pose at each azimuth's own time; Gauss-Newton on the
point-to-line distances between the pairs (normals from the first scan, Huber weights),
the correspondences being re-matched every iteration until convergence. Each sequence is
also fitted on its own, to check that the values are consistent.

Usage:
    python3 calibrate_mulran.py -d /data/mulran/boreas -r /data/mulran/raw -s DCC01 Riverside01
"""

import argparse
import csv
import os.path as osp

import numpy as np
from scipy.spatial import cKDTree

import prepare_mulran as pm
from pyboreas.utils.radar import load_radar

PARAMS = ("res", "yaw", "tx", "ty", "dt", "doppler", "offset")
DERIV_STEP = 0.01  # s, for the ground-truth velocities
SWEEP_MARGIN = 0.2  # s, scans whose sweep is not fully inside the ground truth are skipped
NB_ANCHORS = 200  # anchor scans per sequence
BASELINES = (4, 8, 12)  # scan separations of the aligned pairs (1 to 3 s)
PEAKS_PER_AZ = 8
RANGES = (6.0, 80.0)  # m
MIN_SPEED = 3.0  # m/s
MAX_ITERATIONS = 800


def load_sequence(data_dir, raw_dir, mulran_name, boreas_name, nb_anchors):
    seq_dir = osp.join(data_dir, boreas_name)
    raw_seq = osp.join(raw_dir, mulran_name)
    gt = pm.GroundTruth(pm.load_csv(raw_seq, "global_pose.csv"))
    T_base_radar = (pm.load_base_radar(pm.find_calib(raw_seq, None))
                    @ pm.T_MULRAN_RADAR_BOREAS_RADAR)
    rows = np.genfromtxt(osp.join(seq_dir, "applanix", "radar_poses.csv"), delimiter=",",
                         skip_header=1)
    times = rows[:, 0].astype(np.int64)
    t = times * 1e-6
    full = gt.covers(t - SWEEP_MARGIN) & gt.covers(t + SWEEP_MARGIN)
    speed = np.linalg.norm(rows[:, 4:6], axis=1)
    ok = full & (speed > MIN_SPEED)
    max_base = max(BASELINES)
    moving = [i for i in range(len(times) - max_base)
              if all(ok[i + b] for b in (0,) + BASELINES)]
    anchors = moving[::max(1, len(moving) // nb_anchors)]
    needed = sorted({i + b for i in anchors for b in (0,) + BASELINES})
    data = {i: scan_returns(osp.join(seq_dir, "radar", f"{times[i]}.png"), gt, T_base_radar)
            for i in needed}
    return anchors, data


def scan_returns(path, gt, T_base_radar):
    """Strongest returns of a scan with everything the fit needs, in the world (2D)."""
    stamps, azimuths, _, polar, _ = load_radar(path)
    stamps, azimuths = stamps.ravel() * 1e-6, azimuths.ravel()
    inner = polar[:, 1:-1]
    peak = (inner > polar[:, :-2]) & (inner >= polar[:, 2:]) & (inner > np.percentile(polar, 99.0))
    az, b = np.nonzero(peak)
    b += 1
    order = np.lexsort((-polar[az, b], az))
    az, b = az[order], b[order]
    rank = np.arange(len(az)) - np.searchsorted(az, az)
    az, b = az[rank < PEAKS_PER_AZ], b[rank < PEAKS_PER_AZ]
    left, mid, right = (polar[az, b + k] for k in (-1, 0, 1))
    curv = left - 2 * mid + right
    sub = np.where(np.abs(curv) > 1e-6, 0.5 * (left - right) / np.where(curv == 0, 1, curv), 0.0)
    bins = b + np.clip(sub, -0.5, 0.5)

    t = stamps[az]
    T_wb = gt.poses(t)
    T_wb_prev, T_wb_next = gt.poses(t - DERIV_STEP), gt.poses(t + DERIV_STEP)
    T_wr = T_wb @ T_base_radar
    origin = T_wr[:, :2, 3]
    vel = ((T_wb_next @ T_base_radar)[:, :2, 3] - (T_wb_prev @ T_base_radar)[:, :2, 3]) / (2 * DERIV_STEP)
    heading = np.arctan2(T_wb[:, 1, 0], T_wb[:, 0, 0])
    dheading = (np.arctan2(T_wb_next[:, 1, 0], T_wb_next[:, 0, 0])
                - np.arctan2(T_wb_prev[:, 1, 0], T_wb_prev[:, 0, 0]))
    yaw_rate = np.angle(np.exp(1j * dheading)) / (2 * DERIV_STEP)
    rays = np.stack([np.cos(azimuths[az]), np.sin(azimuths[az]), np.zeros(len(az))], 1)
    dirs = np.einsum("nij,nj->ni", T_wr[:, :3, :3], rays)[:, :2]
    return {"bins": bins, "dirs": dirs, "origin": origin, "vel": vel, "yaw_rate": yaw_rate,
            "heading": heading, "vd": np.einsum("ni,ni->n", vel, dirs)}


def rot(d, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1)


def perp(d):
    return np.stack([-d[:, 1], d[:, 0]], 1)


def points(ret, x):
    """World points of a scan's returns for parameters x, and their Jacobian (N, 2, 7)."""
    res, yaw, tx, ty, dt, k, off = x
    d = rot(ret["dirs"], yaw + ret["yaw_rate"] * dt)
    r = (ret["bins"] + 0.5) * res + off + k * ret["vd"]
    ok = (r > RANGES[0]) & (r < RANGES[1])
    ch, sh = np.cos(ret["heading"]), np.sin(ret["heading"])
    ex, ey = np.stack([ch, sh], 1), np.stack([-sh, ch], 1)  # base x and y axes in the world
    p = ret["origin"] + ret["vel"] * dt + d * r[:, None] + ex * tx + ey * ty
    dp = perp(d) * r[:, None]
    J = np.stack([d * (ret["bins"] + 0.5)[:, None], dp, ex, ey,
                  ret["vel"] + ret["yaw_rate"][:, None] * dp, d * ret["vd"][:, None], d], 2)
    return p[ok], J[ok]


def fit(sequences, free, max_iter, fixed=None, res_per_sequence=False, huber=0.1):
    """Gauss-Newton on the free parameters, pooled over the sequences (the others are held at
    their nominal values, or at the values given in fixed).

    With res_per_sequence, each sequence gets its own resolution, absorbing its ground truth's
    scale error (up to ~2% in MulRan), so that only the radar's own parameters are shared.
    Returns the shared parameters, their standard deviations, the per-sequence resolutions,
    the number of residuals and of iterations.
    """
    x = np.array([pm.SPEC_RADAR_RESOLUTION, 0.0, 0.0, 0.0, 0.0, 0.0, pm.RADAR_OFFSET])
    for p, v in (fixed or {}).items():
        x[PARAMS.index(p)] = v
    shared = np.array([p in free and not (res_per_sequence and p == "res") for p in PARAMS])
    nb_res = len(sequences) if res_per_sequence else 0
    seq_res = np.full(nb_res, x[0])
    tol = np.concatenate([np.full(nb_res, 1e-9),
                          np.array([1e-9, 2e-8, 1e-5, 1e-5, 1e-5, 1e-5, 1e-4])[shared]])
    for it in range(max_iter):
        jac, err = [], []
        for s, (anchors, data) in enumerate(sequences):
            xs = x.copy()
            if res_per_sequence:
                xs[0] = seq_res[s]
            for i in anchors:
                pA, JA = points(data[i], xs)
                tree = cKDTree(pA)
                _, nbrs = tree.query(pA, k=10)
                centred = pA[nbrs] - pA[nbrs].mean(1, keepdims=True)
                eigval, eigvec = np.linalg.eigh(np.einsum("nki,nkj->nij", centred, centred))
                normals, line_like = eigvec[:, :, 0], eigval[:, 0] < 0.1 * eigval[:, 1]
                for b in BASELINES:
                    pB, JB = points(data[i + b], xs)
                    dist, j = tree.query(pB, distance_upper_bound=0.5 if it < 3 else 0.3)
                    sel = np.where(np.isfinite(dist))[0]
                    sel = sel[line_like[j[sel]]]
                    j, n = j[sel], normals[j[sel]]
                    err.append(np.einsum("ni,ni->n", n, pA[j] - pB[sel]))
                    full = np.einsum("ni,nij->nj", n, JA[j] - JB[sel])
                    res_cols = np.zeros((len(sel), nb_res))
                    if res_per_sequence:
                        res_cols[:, s] = full[:, 0]
                    jac.append(np.concatenate([res_cols, full[:, shared]], 1))
        jac, err = np.concatenate(jac), np.concatenate(err)
        w = np.where(np.abs(err) < huber, 1.0, huber / np.maximum(np.abs(err), 1e-12))
        H = (jac * w[:, None]).T @ jac
        step = -np.linalg.solve(H, (jac * w[:, None]).T @ err)
        seq_res += step[:nb_res]
        x[shared] += step[nb_res:]
        if it >= 3 and np.all(np.abs(step) < tol):
            break
    sd = np.sqrt(np.diag(np.linalg.inv(H)) * np.sum(w * err ** 2) / (len(err) - len(step)))
    std = np.zeros(len(PARAMS))
    std[shared] = sd[nb_res:]
    return x, std, seq_res, len(err), it + 1


def describe(x, std):
    units = {"res": ("m", 1, 7), "yaw": ("deg", 180 / np.pi, 3), "tx": ("m", 1, 3),
             "ty": ("m", 1, 3), "dt": ("ms", 1e3, 2), "doppler": ("s", 1, 4),
             "offset": ("m", 1, 3)}
    out = []
    for p, v, s in zip(PARAMS, x, std):
        unit, f, nd = units[p]
        out.append(f"{p} {v * f:+.{nd}f} +- {s * f:.{nd}f} {unit}" if s > 0
                   else f"{p} {v * f:+.{nd}f} {unit} (held)")
    return ", ".join(out)


def main():
    parser = argparse.ArgumentParser(description="Calibrate MulRan's radar against the ground truth.")
    parser.add_argument("-d", "--data", required=True, help="Converted (Boreas-layout) MulRan folder")
    parser.add_argument("-r", "--raw", required=True, help="Raw MulRan folder (ground truth, calibration)")
    parser.add_argument("-s", "--sequences", nargs="+", required=True, help="MulRan sequence names")
    parser.add_argument("-p", "--params", default="res,yaw,tx,ty,doppler",
                        help=f"Parameters to estimate, among {','.join(PARAMS)}")
    parser.add_argument("--anchors", type=int, default=NB_ANCHORS,
                        help="Anchor scans per sequence")
    parser.add_argument("--max_iter", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--set", nargs="+", default=[], metavar="PARAM=VALUE",
                        help="Hold parameters at given values, in the script's units: res in m, "
                             "yaw in deg, tx/ty/offset in m, dt in ms, doppler in s (e.g. res=0.0594654)")
    parser.add_argument("--joint_only", action="store_true",
                        help="Skip the per-sequence fits")
    parser.add_argument("--res_per_sequence", action="store_true",
                        help="In the joint fit, give each sequence its own resolution (absorbing "
                             "its ground truth's scale error) and share only the other parameters")
    args = parser.parse_args()

    free = args.params.split(",")
    to_internal = {"yaw": np.pi / 180, "dt": 1e-3}
    fixed = {}
    for item in args.set:
        p, v = item.split("=")
        fixed[p] = float(v) * to_internal.get(p, 1.0)
    free = [p for p in free if p not in fixed]
    with open(osp.join(args.data, "mulran_sequences.csv")) as f:
        names = {row["mulran_name"]: row["boreas_name"] for row in csv.DictReader(f)}
    sequences = []
    for s in args.sequences:
        print(f"Loading {s} ({names[s]}) ...", flush=True)
        sequences.append(load_sequence(args.data, args.raw, s, names[s], args.anchors))

    if not args.joint_only:
        for s, seq in zip(args.sequences, sequences):
            x, std, _, n, nit = fit([seq], free, args.max_iter, fixed)
            print(f"{s}: {describe(x, std)} ({n} residuals, {nit} iterations)", flush=True)
    if len(sequences) > 1:
        x, std, seq_res, n, nit = fit(sequences, free, args.max_iter, fixed, args.res_per_sequence)
        print(f"JOINT {'+'.join(args.sequences)}: {describe(x, std)} ({n} residuals, {nit} iterations)")
        if args.res_per_sequence:
            print("  per-sequence resolutions: " + ", ".join(
                f"{s} {r:.7f} m (ground-truth scale {r / pm.SPEC_RADAR_RESOLUTION:.4f} vs the spec)"
                for s, r in zip(args.sequences, seq_res)))


if __name__ == "__main__":
    main()
