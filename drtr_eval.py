#!/usr/bin/env python3
"""Evaluate DRTR localization as VTR's teach and repeat results are evaluated.

Each repeat's rel_loc.txt (loc_node: live and reference map pose times, and the live
radar pose in the reference pose's radar frame; the reference is a DRTR submap's pose or
a Dr-BA map's keyframe) is written in VTR's localization result format,
<out>/<teach>/localization_result/<repeat>.txt, and scored with pyboreas' localization
evaluation against the ground truth (errors relative to the reference pose, in the
applanix frame), which writes radar-radar/<repeat>-err.txt. Prints the
longitudinal, lateral and yaw RMSE of each repeat, and those of a reference folder with
the same layout (e.g. VTR's) if given.

Example:
    python3 drtr_eval.py output/drtr_repeat/run --teach boreas-2024-12-05-14-12 \\
        --data /path/to/boreas --ref /path/to/thesis_results/DRTR
"""

import argparse
import contextlib
import io
import os
import os.path as osp

import numpy as np


def se2_to_T(x, y, theta):
    T = np.eye(4)
    c, s = np.cos(theta), np.sin(theta)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = x, y
    return T


def rmse(err_file):
    """(long, lat, yaw_deg) RMSE from a *-err.txt (columns: lat long vert roll pitch yaw[deg])."""
    e = np.loadtxt(err_file, ndmin=2)
    r = np.sqrt(np.mean(e ** 2, axis=0))
    return r[1], r[0], r[5]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("runs", help="loc_node output folder (one <repeat>/rel_loc.txt per repeat)")
    parser.add_argument("--teach", required=True, help="Teach sequence ID")
    parser.add_argument("--data", required=True, help="Folder holding the sequences (ground truth)")
    parser.add_argument("--out", default=None, help="Output folder (default: <runs>/eval)")
    parser.add_argument("--ref", default=None,
                        help="Reference results with the same layout, <ref>/<teach>/localization_result/")
    parser.add_argument("--plots", action="store_true", help="Also save pyboreas' plots")
    args = parser.parse_args()

    from pyboreas.eval.localization import eval_local

    out = osp.join(args.out or osp.join(args.runs, "eval"), args.teach, "localization_result")
    err_dir = osp.join(out, "radar-radar")
    os.makedirs(err_dir, exist_ok=True)
    repeats = sorted(d for d in os.listdir(args.runs) if osp.isfile(osp.join(args.runs, d, "rel_loc.txt")))
    if not repeats:
        raise SystemExit(f"No <repeat>/rel_loc.txt in {args.runs}")

    for seq in repeats:
        d = np.loadtxt(osp.join(args.runs, seq, "rel_loc.txt"), ndmin=2)
        gt_times = np.loadtxt(osp.join(args.data, seq, "applanix", "radar_poses.csv"), delimiter=",",
                              skiprows=1, usecols=0, ndmin=1).astype(np.int64)
        times = d[:, 0].astype(np.int64)
        missing = np.setdiff1d(gt_times, times)
        if len(missing):
            print(f"{seq}: {len(missing)} of {len(gt_times)} frames have no localization; skipped")
            continue
        _, first = np.unique(times, return_index=True)
        with open(osp.join(out, seq + ".txt"), "w") as f:
            for row in d[np.sort(first)]:
                T = se2_to_T(row[2], row[3], row[4])
                f.write(f"{int(row[0])} {int(row[1])} " + " ".join(f"{v:.12g}" for v in T[:3].ravel()) + "\n")

    if not any(f.endswith(".txt") for f in os.listdir(out)):
        raise SystemExit("No complete repeat to evaluate")
    with contextlib.redirect_stdout(io.StringIO()):
        if args.plots:
            eval_local(out, args.data, args.teach, "radar", "radar", 2, err_dir)
        else:
            import pyboreas.eval.localization as loc
            plot = loc.plot_loc_stats
            loc.plot_loc_stats = lambda *a, **k: None
            try:
                eval_local(out, args.data, args.teach, "radar", "radar", 2, err_dir)
            finally:
                loc.plot_loc_stats = plot

    print(f"{'repeat':26s} {'long':>7s} {'lat':>7s} {'yaw':>7s}" + ("   ref long     lat     yaw" if args.ref else ""))
    rows, ref_rows = [], []
    for seq in repeats:
        err = osp.join(err_dir, seq + "-err.txt")
        if not osp.exists(err):
            continue
        r = rmse(err)
        rows.append(r)
        line = f"{seq:26s} {r[0]:7.3f} {r[1]:7.3f} {r[2]:7.3f}"
        ref = args.ref and osp.join(args.ref, args.teach, "localization_result", "radar-radar", seq + "-err.txt")
        if ref and osp.exists(ref):
            q = rmse(ref)
            ref_rows.append(q)
            line += f"   {q[0]:8.3f} {q[1]:7.3f} {q[2]:7.3f}"
        print(line)
    if rows:
        m = np.mean(rows, axis=0)
        line = f"{'mean':26s} {m[0]:7.3f} {m[1]:7.3f} {m[2]:7.3f}"
        if len(ref_rows) == len(rows):
            q = np.mean(ref_rows, axis=0)
            line += f"   {q[0]:8.3f} {q[1]:7.3f} {q[2]:7.3f}"
        print(line)
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
