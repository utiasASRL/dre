#!/usr/bin/env python3
"""Build the DRTR vertex and submap table of a DRO run saved with --ba_inputs.

Replays the local maps and their poses (local_maps/, odometry_2d/) through the same
SubmapTable dro_node uses with save_submaps, with the submap options and T_axle_radar
of the run's dro_config.yaml unless overridden.

Example:
    python3 build_submaps.py output/poses/boreas-2024-12-05-14-12
"""

import argparse
import os
import os.path as osp
import sys

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "dre", "dro"))
from submap_table import SubmapTable, kDefaultSubmapOpts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("seq_dir", help="DRO output folder of the sequence")
    parser.add_argument("--name", default="drtr",
                        help="Output folder, inside seq_dir")
    for key, value in kDefaultSubmapOpts.items():
        parser.add_argument(f"--{key}", type=float, default=None,
                            help=f"Override the run's value (default {value})")
    args = parser.parse_args()

    seq_dir = osp.normpath(args.seq_dir)
    seq = osp.basename(seq_dir)
    with open(osp.join(seq_dir, "dro_config.yaml")) as f:
        dro_opts = yaml.safe_load(f)
    opts = dict(kDefaultSubmapOpts)
    opts.update(dro_opts.get("submaps", {}))
    for key in kDefaultSubmapOpts:
        if getattr(args, key) is not None:
            opts[key] = getattr(args, key)
    res = float(dro_opts["direct"]["local_map_res"])

    poses = np.loadtxt(osp.join(seq_dir, "odometry_2d", seq + ".txt"), ndmin=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table = SubmapTable(opts, dro_opts["estimation"]["T_axle_radar"], osp.join(seq_dir, args.name), device)
    for row in poses:
        t_us = int(row[0])
        local_map = cv2.imread(osp.join(seq_dir, "local_maps", f"{t_us}.png"), cv2.IMREAD_GRAYSCALE)
        if local_map is None:
            raise FileNotFoundError(f"Missing local map {t_us}.png")
        table.step(t_us, row[1:4], local_map, res)
    table.close()
    print(f"{seq}: {len(poses)} frames, {table.nb_vertices} vertices, {table.nb_submaps} submaps "
          f"-> {osp.join(seq_dir, args.name)}")


if __name__ == "__main__":
    main()
