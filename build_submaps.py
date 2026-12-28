#!/usr/bin/env python3
"""Build the DRTR teach submaps of a DRO run saved with --ba_inputs.

Replays the local maps (local_maps/) with the poses of odometry_2d/, or of another
`timestamp(us) x y theta` file, through the same SubmapBuilder as submap_node, with the options of --config (each can be
overridden on the command line).

Example:
    python3 build_submaps.py output/poses/boreas-2024-12-05-14-12
"""

import argparse
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "dre", "ba"))
from submap_builder import SubmapBuilder, kSubmapOptKeys, loadSubmapOpts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("seq_dir", help="DRO output folder of the sequence")
    parser.add_argument("--name", default="drtr", help="Output folder, inside seq_dir")
    parser.add_argument("--poses", default=None,
                        help="Pose file of the local maps (default: odometry_2d/<sequence>.txt)")
    parser.add_argument("--config", default=osp.join(osp.dirname(osp.abspath(__file__)), "config",
                                                     "config_submaps.yaml"), help="Submap config")
    for key in kSubmapOptKeys:
        parser.add_argument(f"--{key}", type=float, default=None, help="Overrides the config")
    args = parser.parse_args()

    seq_dir = osp.normpath(args.seq_dir)
    seq = osp.basename(seq_dir)
    with open(osp.join(seq_dir, "dro_config.yaml")) as f:
        res = float(yaml.safe_load(f)["direct"]["local_map_res"])
    poses = np.loadtxt(args.poses or osp.join(seq_dir, "odometry_2d", seq + ".txt"), ndmin=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opts = loadSubmapOpts(args.config)
    opts.update({k: getattr(args, k) for k in kSubmapOptKeys if getattr(args, k) is not None})
    builder = SubmapBuilder(osp.join(seq_dir, args.name), seq, device, opts)
    step_s = 0.0
    for row in poses:
        t_us = int(row[0])
        local_map = cv2.imread(osp.join(seq_dir, "local_maps", f"{t_us}.png"), cv2.IMREAD_GRAYSCALE)
        if local_map is None:
            raise FileNotFoundError(f"Missing local map {t_us}.png")
        t0 = time.perf_counter()
        builder.step(t_us, row[1:4], local_map, res)
        step_s += time.perf_counter() - t0
    print(f"{seq}: {len(poses)} frames, {builder.nb_submaps} submaps -> {osp.join(seq_dir, args.name)} "
          f"({1000.0 * step_s / max(len(poses), 1):.1f} ms/frame)")


if __name__ == "__main__":
    main()
