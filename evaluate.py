#!/usr/bin/env python3
"""Evaluate DRO and Dr-PoGO results against a dataset's ground truth.

Each results folder holds one folder per sequence, as written by the nodes:
  <seq>/odometry_result/<seq>.txt   DRO, time + 3x4 T_radar_world per row
  <seq>/pose_graph_traj.txt         Dr-PoGO, time x y theta per row
  <seq>/ba_traj.txt                 Dr-BA keyframes, time x y theta per row
  <seq>/loop_closures.csv           accepted loop closures (optional)
Ground truth comes from the dataset adapter of <data>/<seq>. A trajectory needs an estimate at
the timestamp of every ground-truth pose, and is evaluated at these only: scans without ground
truth are ignored, and a missing estimate raises an exception. Dr-BA only estimates keyframes,
so it is evaluated at those with ground truth. All metrics are 2D:
  KITTI drift   translation (%) and rotation (deg/m) error over 100-800 m segments
  ATE           RMSE of positions after a rigid 2D alignment (m)
  EPE           position error of the last pose relative to the first (m)

Writes <seq>/<seq>_errors.csv per sequence and summary.csv per results folder, and with
--plots the aligned trajectories and the loop closures next to them. Several results
folders are compared side by side.

Usage:
  evaluate.py --data <dataset dir> [name=]<results dir> [...] [--seq ...] [--plots]
"""
import argparse
import os
import os.path as osp
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "dre"))
from radar_datasets import open_sequence  # noqa: E402
from radar_datasets.base import require  # noqa: E402

COLORS = {"DRO": "orange", "PoGO": "blue", "BA": "purple", "GT": "red", "loop": "green"}


# ---------------------------------------------------------------- loading
def se2_to_T(x, y, theta):
    T = np.tile(np.eye(4), (len(x), 1, 1))
    c, s = np.cos(theta), np.sin(theta)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s, s, c
    T[:, 0, 3], T[:, 1, 3] = x, y
    return T


def load_dro(path):
    d = np.loadtxt(path)
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :4] = d[:, 1:13].reshape(-1, 3, 4)
    return d[:, 0].astype(np.int64), np.linalg.inv(T)


def load_pogo(path):
    d = np.loadtxt(path)
    return d[:, 0].astype(np.int64), se2_to_T(d[:, 1], d[:, 2], d[:, 3])


def load_loops(path):
    if not osp.exists(path):
        return None
    return pd.read_csv(path)[["t_i", "t_j"]].to_numpy(np.int64)


# ---------------------------------------------------------------- ground truth
class MissingEstimatesError(Exception):
    """A trajectory has no estimate at the timestamp of some ground-truth poses."""


def match(gt_times, gt_poses, times, poses, keyframes_only=False):
    """Timestamps, ground truth and estimates at the ground-truth poses. Every one of them needs
    an estimate with the same timestamp, except for a trajectory made of keyframes only."""
    common, i_gt, i_est = np.intersect1d(gt_times, times, return_indices=True)
    missing = np.setdiff1d(gt_times, common)
    if len(common) == 0 or (len(missing) and not keyframes_only):
        raise MissingEstimatesError(f"no estimate for {len(missing)} of the {len(gt_times)} "
                                    f"ground-truth poses, the first one at {missing[0]} us")
    return common, gt_poses[i_gt], poses[i_est]


def planar(T):
    """Projected onto the world xy plane (heading only), relative to the first pose."""
    P = se2_to_T(T[:, 0, 3], T[:, 1, 3], np.arctan2(T[:, 1, 0], T[:, 0, 0]))
    # Keep sensors mounted upside down in the world frame upside down
    flip = np.sign(T[:, 2, 2])
    P[:, :3, 1:3] *= flip[:, None, None]
    P = np.linalg.inv(P[0])[None] @ P
    return se2_to_T(P[:, 0, 3], P[:, 1, 3], np.arctan2(P[:, 1, 0], P[:, 0, 0]))


# ---------------------------------------------------------------- metrics
def kitti(gt, est, step):
    """KITTI drift (%, deg/m) of SE(2) trajectories T_world_radar."""
    odometry = require("pyboreas.utils.odometry", "requirements.txt")
    err, lengths = odometry.calc_sequence_errors(list(np.linalg.inv(gt)), list(np.linalg.inv(est)), step, 2)
    if not err:
        return np.nan, np.nan
    try:
        t, r, _, _ = odometry.get_stats(err, lengths)
    except ZeroDivisionError:  # trajectory shorter than the longest segment length
        return np.nan, np.nan
    return t, r


def ate(gt, est):
    """Position RMSE after aligning `est` to `gt` with a 2D rotation and translation."""
    g, e = gt[:, :2, 3], est[:, :2, 3]
    gc, ec = g.mean(0), e.mean(0)
    U, _, Vt = np.linalg.svd((e - ec).T @ (g - gc))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    aligned = (e - ec) @ R.T + gc
    return float(np.sqrt(np.mean(np.sum((g - aligned) ** 2, axis=1)))), aligned


def epe(gt, est):
    return float(np.linalg.norm((np.linalg.inv(gt[-1]) @ est[-1])[:2, 3]))


def evaluate(times, gt_poses, poses):
    """Metrics of the poses estimated at the ground truth's timestamps."""
    gt, est = planar(gt_poses), planar(poses)
    step = max(1, round(1e6 / np.median(np.diff(times))))  # about one second
    t_err, r_err = kitti(gt, est, step)
    ate_m, aligned = ate(gt, est)
    metrics = {"frames": len(times), "kitti_t_%": t_err, "kitti_r_deg/m": r_err,
               "ATE_m": ate_m, "EPE_m": epe(gt, est)}
    return metrics, {"t": times, "gt": gt[:, :2, 3], "est": est[:, :2, 3], "aligned": aligned}


# ---------------------------------------------------------------- plots
def view(xy):
    """Trajectories are in the radar frame (z down): flip y for a view from above."""
    return xy[..., 0], -xy[..., 1]


def plot_aligned(traj, method, path):
    plt.figure(figsize=(6, 6))
    plt.plot(*view(traj["aligned"]), color=COLORS[method], label=method, linewidth=0.5)
    plt.plot(*view(traj["gt"]), color=COLORS["GT"], label="GT", linewidth=0.5, linestyle="--")
    plt.legend(loc="upper left")
    plt.xlabel("x (m)")
    plt.ylabel("-y (m)")
    plt.axis("equal")
    plt.savefig(path)
    plt.close()


def plot_trajectories(trajs, loops, seq, path):
    plt.figure(figsize=(6, 6))
    first = next(iter(trajs.values()))
    plt.plot(*view(first["gt"]), color=COLORS["GT"], label="GT", linewidth=0.5, linestyle="--")
    for method, traj in trajs.items():
        plt.plot(*view(traj["est"]), color=COLORS[method], label=method, linewidth=0.5)
    if loops is not None and "DRO" in trajs:
        dro = trajs["DRO"]
        for k, pair in enumerate(loops):
            idx = np.searchsorted(dro["t"], pair).clip(0, len(dro["t"]) - 1)
            plt.plot(*view(dro["est"][idx]), color=COLORS["loop"], alpha=0.5, linewidth=0.5,
                     label="Loop closure" if k == 0 else None)
    plt.legend(loc="upper left")
    plt.xlabel("x (m)")
    plt.ylabel("-y (m)")
    plt.axis("equal")
    plt.title(seq)
    plt.savefig(path)
    plt.close()


# ---------------------------------------------------------------- main
def evaluate_sequence(seq_dir, sequence, plots):
    gt = sequence.gt_radar_poses()
    if gt is None:
        raise ValueError("no ground truth")

    seq = sequence.sequence_id
    sources = {"DRO": (osp.join(seq_dir, "odometry_result", seq + ".txt"), load_dro),
               "PoGO": (osp.join(seq_dir, "pose_graph_traj.txt"), load_pogo),
               "BA": (osp.join(seq_dir, "ba_traj.txt"), load_pogo)}
    rows, trajs = {}, {}
    for method, (path, load) in sources.items():
        if osp.exists(path):
            try:
                matched = match(*gt, *load(path), keyframes_only=method == "BA")
            except MissingEstimatesError as e:
                raise MissingEstimatesError(f"{path}: {e}") from None
            rows[method], trajs[method] = evaluate(*matched)
    if not rows:
        raise ValueError("no trajectory")
    loops = load_loops(osp.join(seq_dir, "loop_closures.csv"))
    df = pd.DataFrame(rows).T.astype({"frames": int})
    df["loops"] = pd.array([len(loops) if loops is not None else None] * len(df), dtype="Int64")
    df.to_csv(osp.join(seq_dir, f"{seq}_errors.csv"), index_label="method")

    if plots:
        for method, traj in trajs.items():
            plot_aligned(traj, method, osp.join(seq_dir, f"{seq}_{method.lower()}_aligned.pdf"))
        plot_trajectories(trajs, loops, seq, osp.join(seq_dir, f"{seq}_trajectories.pdf"))
    return df


def evaluate_results(results_dir, data_dir, dataset, seqs, plots):
    rows = []
    for seq in sorted(os.listdir(results_dir)):
        seq_dir, data_seq = osp.join(results_dir, seq), osp.join(data_dir, seq)
        if (seqs and seq not in seqs) or not osp.isdir(seq_dir) or not osp.isdir(data_seq):
            continue
        try:
            sequence = open_sequence(data_seq, dataset)
            df = evaluate_sequence(seq_dir, sequence, plots)
        except MissingEstimatesError:
            raise
        except Exception as e:
            print(f"{seq}: skipped ({type(e).__name__}: {e})")
            continue
        df.insert(0, "group", sequence.sequence_group() or "")
        df.insert(0, "sequence", seq)
        rows.append(df.reset_index(names="method"))
    if not rows:
        return None
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(osp.join(results_dir, "summary.csv"), index=False)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", nargs="+", metavar="[NAME=]RESULTS",
                    help="results folders, one subfolder per sequence")
    ap.add_argument("--data", required=True, help="dataset folder, one subfolder per sequence")
    ap.add_argument("--dataset", default=None, help="adapter name (default: detected)")
    ap.add_argument("--seq", nargs="+", default=None, help="only these sequences")
    ap.add_argument("--plots", action="store_true", help="save trajectory plots")
    a = ap.parse_args()

    metrics = ["kitti_t_%", "kitti_r_deg/m", "ATE_m", "EPE_m"]
    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    pd.set_option("display.width", 200)
    summaries = {}
    for spec in a.results:
        name, results_dir = spec.split("=", 1) if "=" in spec else (spec, spec)
        summary = evaluate_results(results_dir, a.data, a.dataset, a.seq, a.plots)
        if summary is None:
            print(f"{results_dir}: nothing evaluated")
            continue
        summaries[name] = summary
        print(f"\n=== {name}")
        print(summary.drop(columns="group").to_string(index=False))
        if summary.group.str.len().any():
            print("\nMean per group:")
            print(summary.groupby(["group", "method"])[metrics].mean().to_string())
        print("\nMean:")
        print(summary.groupby("method")[metrics].mean().to_string())

    if len(summaries) > 1:
        key = ["sequence", "method"]
        table = pd.concat({r: s.set_index(key)[metrics] for r, s in summaries.items()}, axis=1)
        table = table.swaplevel(axis=1)[[(m, r) for m in metrics for r in summaries]]
        print("\n=== Comparison")
        print(table.to_string())


if __name__ == "__main__":
    main()
