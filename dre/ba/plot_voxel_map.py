#!/usr/bin/env python3
"""Plot a voxel map and the poses it was built from.

Usage: plot_voxel_map.py <folder with voxel_map.bin> [output.png]
Writes <folder>/voxel_map.png by default.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from voxel_map_io import load_voxel_map, rasterize, to_display


def plot_voxel_map(map_dir, out_path=None):
    voxel_map = load_voxel_map(os.path.join(map_dir, "voxel_map.bin"))
    voxels, res = voxel_map.voxels, voxel_map.res

    img, extent = rasterize(voxels, res)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img.T, origin="lower", cmap="magma_r", vmin=0.0, vmax=1.0, extent=extent,
              interpolation="nearest")
    if voxel_map.poses:
        poses = np.array(voxel_map.poses)
        ax.plot(*to_display(poses[:, 1], poses[:, 2]), color="tab:green", linewidth=0.8)
    ax.set_title(f"{voxel_map.sequence_id} ({len(voxels)} voxels at {res:g} m, {len(voxel_map.poses)} poses)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("-y (m)")
    ax.set_aspect("equal")
    out_path = out_path or os.path.join(map_dir, "voxel_map.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    plot_voxel_map(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
