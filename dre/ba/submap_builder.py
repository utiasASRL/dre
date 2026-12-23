"""DRTR teach-run submaps: a map made of DRO local maps, each a voxel_map.bin.

Each frame's blurred local map is compared with the last submap's (cosine similarity after
undoing their relative pose); a new submap is made from the frame when the score drops below
min_score, or past max_translation m / max_rotation deg from the last submap. A submap is
the blurred local map sampled on the map-frame voxel grid, written as <out_dir>/<id>.bin
with its frame's pose as the only pose.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from voxel_map_io import save_voxel_map

kSubmapOptKeys = ('min_score', 'max_translation', 'max_rotation', 'blur_sigma', 'map_res')


# Submap options from a config file (config/config_submaps.yaml)
def loadSubmapOpts(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    missing = [k for k in kSubmapOptKeys if k not in cfg]
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    return {k: float(cfg[k]) for k in kSubmapOptKeys}


# OpenCV's Gaussian kernel for the given sigma
def gaussianKernel(sigma):
    ksize = int(math.ceil(6.0 * sigma)) | 1
    x = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    k = np.exp(-x * x / (2.0 * sigma * sigma))
    return k / k.sum()


# Pose b in the frame of pose a, both (x, y, theta)
def relativePose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    dth = math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2]))
    return c * dx + s * dy, -s * dx + c * dy, dth


class SubmapBuilder:
    def __init__(self, out_dir, sequence_id, device, opts):
        self.opts = opts
        self.out_dir = out_dir
        self.sequence_id = sequence_id
        self.device = device
        os.makedirs(out_dir, exist_ok=True)

        k = torch.tensor(gaussianKernel(self.opts['blur_sigma']), dtype=torch.float32, device=device)
        self.kernel_h = k.view(1, 1, 1, -1)
        self.kernel_v = k.view(1, 1, -1, 1)
        self.pad = (k.numel() - 1) // 2

        self.pose_ref = None  # (x, y, theta) of the last submap
        self.ref = None  # blurred local map of the last submap
        self.nb_frames = 0
        self.nb_submaps = 0

    # Blurred local map scaled to [0, 1] and quantized to 8 bits, as a float image in [0, 1]
    def blur(self, local_map_u8):
        img = local_map_u8.to(device=self.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        p = self.pad
        img = F.conv2d(F.pad(img, (p, p, 0, 0), mode='reflect'), self.kernel_h)
        img = F.conv2d(F.pad(img, (0, 0, p, p), mode='reflect'), self.kernel_v)
        mn, mx = torch.aminmax(img)
        img = ((img - mn) / torch.clamp(mx - mn, min=1e-9)).clamp(0.0, 1.0)
        return (torch.round(img * 255.0) / 255.0)[0, 0]

    # Cosine similarity of the reference warped to the current frame and the current map, where
    # (tx, ty, th) is the reference pose in the current frame
    def score(self, current, rel, res):
        tx, ty, th = rel
        h, w = current.shape
        a = (w - 1) / 2.0 * res
        b = (h - 1) / 2.0 * res
        c, s = math.cos(th), math.sin(th)
        # Normalized pixel coordinates of the reference sampled by each current pixel
        # (x up the rows, y along the columns, origin at the image centre)
        theta = torch.tensor([[[c, s * b / a, (s * tx - c * ty) / a],
                               [-s * a / b, c, (c * tx + s * ty) / b]]], dtype=torch.float32, device=self.device)
        grid = F.affine_grid(theta, (1, 1, h, w), align_corners=True)
        warped = F.grid_sample(self.ref.view(1, 1, h, w), grid, mode='bilinear', padding_mode='border',
                               align_corners=True)[0, 0]
        norm = float(torch.sqrt((warped * warped).sum() * (current * current).sum()))
        return float((warped * current).sum()) / norm if norm > 1e-9 else 1.0

    # Map-frame voxels covered by an image with pose (x, y, theta), sampled bilinearly
    def voxels(self, img, res, pose):
        h, w = img.shape
        cu, cv = 0.5 * (w - 1), 0.5 * (h - 1)
        R = self.opts['map_res']
        x, y, th = pose
        reach = math.hypot(cu, cv) * res
        ix, iy = np.meshgrid(np.arange(math.floor((x - reach) / R), math.ceil((x + reach) / R) + 1),
                             np.arange(math.floor((y - reach) / R), math.ceil((y + reach) / R) + 1), indexing='ij')
        ix, iy = ix.ravel(), iy.ravel()
        c, s = math.cos(th), math.sin(th)
        dx, dy = ix * R - x, iy * R - y
        u = (-s * dx + c * dy) / res + cu
        v = -(c * dx + s * dy) / res + cv
        a, b = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        keep = (a >= 0) & (b >= 0) & (a < w - 1) & (b < h - 1)
        ix, iy, u, v, a, b = ix[keep], iy[keep], u[keep], v[keep], a[keep], b[keep]
        ut, vt = u - a, v - b
        # Only the pixels used leave the device
        idx = torch.from_numpy(b * w + a).to(img.device)
        flat = img.reshape(-1)
        p00, p10, p01, p11 = (flat[idx + o].double().cpu().numpy() for o in (0, w, 1, w + 1))
        val = (1 - ut) * (1 - vt) * p00 + (1 - ut) * vt * p10 + ut * (1 - vt) * p01 + ut * vt * p11
        return ix.astype(np.int32), iy.astype(np.int32), val

    def step(self, t_us, pose, local_map_u8, res):
        """local_map_u8: 8-bit local map (torch tensor or numpy array) with pose (x, y, theta) in
        the map frame, res its m / pixel. Returns True if a submap was made from it."""
        if not torch.is_tensor(local_map_u8):
            local_map_u8 = torch.from_numpy(np.ascontiguousarray(local_map_u8))
        self.nb_frames += 1
        current = self.blur(local_map_u8)
        if self.ref is not None and self.ref.shape == current.shape:
            rx, ry, rth = relativePose(self.pose_ref, pose)
            if (math.hypot(rx, ry) < self.opts['max_translation']
                    and abs(rth) * 180.0 / math.pi < self.opts['max_rotation']
                    and self.score(current, relativePose(pose, self.pose_ref), res) >= self.opts['min_score']):
                return False

        self.ref = current
        self.pose_ref = tuple(float(p) for p in pose)
        ix, iy, val = self.voxels(current, res, self.pose_ref)
        save_voxel_map(os.path.join(self.out_dir, f'{self.nb_submaps:06d}.bin'), self.sequence_id,
                       self.opts['map_res'], [(int(t_us),) + self.pose_ref], ix, iy, val)
        self.nb_submaps += 1
        return True
