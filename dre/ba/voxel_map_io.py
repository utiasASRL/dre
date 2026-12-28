"""Reader for voxel_map.bin files.

Layout (little endian):
  uint32 sequence_id length, sequence_id bytes (UTF-8)
  double res, uint32 num_poses, uint32 num_voxels
  num_poses x (int64 timestamp_us, double x, double y, double yaw)
  num_voxels x (int32 x, int32 y, double intensity)

Maps are in a radar frame with z down. Viewers show them from above, which flips y and yaw.

A map is one voxel_map.bin or a folder of them (DRTR submaps, all in the same map frame).
"""

import glob
import os
import struct
from typing import List, NamedTuple, Tuple

import numpy as np

POSE_DTYPE = np.dtype([("t", "<i8"), ("x", "<f8"), ("y", "<f8"), ("yaw", "<f8")])
VOXEL_DTYPE = np.dtype([("x", "<i4"), ("y", "<i4"), ("intensity", "<f8")])


class VoxelMap(NamedTuple):
    sequence_id: str
    res: float
    poses: List[Tuple[int, float, float, float]]  # (timestamp_us, x, y, yaw)
    voxels: np.ndarray  # structured array with fields x, y (voxel indices) and intensity


def map_files(path):
    """The voxel_map.bin files of a map: the file itself, or the sorted .bin files of a folder."""
    if not os.path.isdir(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, "*.bin")))
    if not files:
        raise ValueError(f"no .bin file in {path}")
    return files


def load_voxel_map(path) -> VoxelMap:
    """One voxel map, or the union of a folder's maps: their poses in order and their nonzero
    voxels, a voxel in several maps keeping the intensity of the first."""
    maps = [_load_file(f) for f in map_files(path)]
    if len(maps) == 1:
        return maps[0]
    voxels = np.concatenate([m.voxels[m.voxels["intensity"] > 0] for m in maps])
    keys = voxels["x"].astype(np.int64) << 32 | (voxels["y"].astype(np.int64) & 0xFFFFFFFF)
    _, first = np.unique(keys, return_index=True)
    return VoxelMap(maps[0].sequence_id, maps[0].res, [p for m in maps for p in m.poses], voxels[np.sort(first)])


def save_voxel_map(path, sequence_id, res, poses, ix, iy, intensity):
    """Writes a voxel_map.bin: poses as (timestamp_us, x, y, yaw) rows, voxel indices ix, iy."""
    seq = sequence_id.encode("utf-8")
    pose_arr = np.array([tuple(p) for p in poses], dtype=POSE_DTYPE)
    vox = np.empty(len(ix), dtype=VOXEL_DTYPE)
    vox["x"], vox["y"], vox["intensity"] = ix, iy, intensity
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(seq)) + seq)
        f.write(struct.pack("<dII", res, len(pose_arr), len(vox)))
        f.write(pose_arr.tobytes())
        f.write(vox.tobytes())


def _load_file(path) -> VoxelMap:
    with open(path, "rb") as f:
        seq_len, = struct.unpack("<I", _read(f, 4))
        sequence_id = _read(f, seq_len).decode("utf-8")
        res, num_poses, num_voxels = struct.unpack("<dII", _read(f, 16))
        poses = np.frombuffer(_read(f, num_poses * POSE_DTYPE.itemsize), dtype=POSE_DTYPE)
        voxels = np.frombuffer(_read(f, num_voxels * VOXEL_DTYPE.itemsize), dtype=VOXEL_DTYPE)
    return VoxelMap(sequence_id, res, poses.tolist(), voxels)


def voxel_dict(voxels):
    """{(x, y): intensity} from a structured voxel array."""
    return dict(zip(zip(voxels["x"].tolist(), voxels["y"].tolist()), voxels["intensity"].tolist()))


def to_display(x, y, yaw=None):
    """Map frame (z down) to the view from above, and back: y and yaw change sign."""
    if yaw is None:
        return x, -y
    return x, -y, -yaw


def rasterize(voxels, res):
    """Viewed-from-above image of a structured voxel array.

    Returns img[ix, iy] (NaN where empty, intensities clipped to [0, 0.6] and scaled so 0.3 is
    1.0; show with imshow(img.T, origin="lower")) and its extent [xmin, xmax, ymin, ymax] in m.
    """
    ix, iy = to_display(voxels["x"].astype(np.int64), voxels["y"].astype(np.int64))
    ix_min, iy_min = ix.min(), iy.min()
    img = np.full((ix.max() - ix_min + 1, iy.max() - iy_min + 1), np.nan, dtype=np.float32)
    img[ix - ix_min, iy - iy_min] = np.clip(voxels["intensity"], 0.0, 0.6) / 0.3
    extent = [ix_min * res, (ix.max() + 1) * res, iy_min * res, (iy.max() + 1) * res]
    return img, extent


def _read(f, size):
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"truncated voxel map file: {f.name}")
    return data
