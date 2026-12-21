"""Teach-run vertex and submap table for teach-and-repeat localization (DRTR).

A vertex is created every vertex_max_translation metres or vertex_max_rotation degrees
of robot (axle) frame motion. At each vertex, the blurred local map is compared with
the one of the last submap (scaled cross-correlation after undoing the relative pose);
a new submap is created when the score drops below min_registration_score, or past the
max_translation / max_rotation caps. Each submap is the local map of its vertex.

Outputs, in out_dir:
    vertices.txt  t_us x y theta submap_id      (pose of the radar in the DRO frame)
    submaps.txt   submap_id t_us x y theta png  (png relative to the sequence folder)
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from pylgmath import Transformation

kDefaultSubmapOpts = {
    'vertex_max_translation': 1.0,  # m
    'vertex_max_rotation': 10.0,  # deg
    'min_registration_score': 0.95,
    'max_translation': 100.0,  # m
    'max_rotation': 90.0,  # deg
    'blur_sigma': 3.0,  # pixels, kernel size is (ceil(6 * sigma) | 1)
}


# Planar pose of the radar in the DRO frame as a transformation
def poseTransform(x, y, theta):
    T = np.eye(4)
    c, s = math.cos(theta), math.sin(theta)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return Transformation(T_ba=T)


# Inverse of a transformation (Transformation.inverse() reprojects the rotation through its
# logarithm, which fails for rotations of pi, e.g. the upside-down radar's T_axle_radar)
def inverse(T):
    C = T.C_ba()
    T_inv = np.eye(4)
    T_inv[:3, :3] = C.T
    T_inv[:3, 3:] = -C.T @ T.r_ab_inb()
    return Transformation(T_ba=T_inv)


# Norms of the translation (rho) and rotation (phi, deg) of a transformation's se(3) vector
def vecNorms(T):
    xi = T.vec().ravel()
    return float(np.linalg.norm(xi[:3])), float(np.linalg.norm(xi[3:])) * 180.0 / math.pi


# OpenCV's Gaussian kernel for the given sigma
def gaussianKernel(sigma):
    ksize = int(math.ceil(6.0 * sigma)) | 1
    x = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    k = np.exp(-x * x / (2.0 * sigma * sigma))
    return k / k.sum()


class SubmapTable:
    def __init__(self, opts, T_axle_radar, out_dir, device, png_dir=None, image_writer=None):
        """opts: kDefaultSubmapOpts keys. T_axle_radar: 4x4 radar to axle transform.
        png_dir: folder (relative to the sequence folder, the parent of out_dir) where the
        submap local maps are written with image_writer, or None if they are written elsewhere
        under local_maps/<t_us>.png."""
        self.opts = dict(kDefaultSubmapOpts)
        self.opts.update(opts or {})
        self.device = device
        self.out_dir = out_dir
        self.seq_dir = os.path.dirname(os.path.normpath(out_dir))
        self.png_dir = png_dir
        self.image_writer = image_writer

        self.T_axle_radar = Transformation(T_ba=np.asarray(T_axle_radar, dtype=np.float64))

        k = torch.tensor(gaussianKernel(self.opts['blur_sigma']), dtype=torch.float32, device=device)
        self.kernel_h = k.view(1, 1, 1, -1)
        self.kernel_v = k.view(1, 1, -1, 1)
        self.pad = (k.numel() - 1) // 2

        os.makedirs(out_dir, exist_ok=True)
        if png_dir is not None:
            os.makedirs(os.path.join(self.seq_dir, png_dir), exist_ok=True)
        self.vertex_file = open(os.path.join(out_dir, 'vertices.txt'), 'w')
        self.submap_file = open(os.path.join(out_dir, 'submaps.txt'), 'w')

        self.T_last_vertex = None
        self.T_ref = None  # pose of the last submap
        self.ref = None  # blurred local map of the last submap, float in [0, 1]
        self.ref_energy = 0.0  # sum of its squares
        self.res = None
        self.nb_vertices = 0
        self.nb_submaps = 0

    def close(self):
        self.vertex_file.close()
        self.submap_file.close()

    # Motion of the robot (axle) frame from radar pose T_a to radar pose T_b
    def robotMotion(self, T_a, T_b):
        return self.T_axle_radar @ inverse(T_a) @ T_b @ inverse(self.T_axle_radar)

    # Blurred local map scaled to [0, 1] and quantized to 8 bits, as a float image in [0, 1]
    def blur(self, local_map_u8):
        img = local_map_u8.to(device=self.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        p = self.pad
        img = F.conv2d(F.pad(img, (p, p, 0, 0), mode='reflect'), self.kernel_h)
        img = F.conv2d(F.pad(img, (0, 0, p, p), mode='reflect'), self.kernel_v)
        mn, mx = torch.aminmax(img)
        img = ((img - mn) / torch.clamp(mx - mn, min=1e-9)).clamp(0.0, 1.0)
        return (torch.round(img * 255.0) / 255.0)[0, 0]

    # sum(reference warped to the current frame * current) / sum(reference^2), where
    # T_cur_ref maps reference-frame points to the current frame
    def score(self, current, T_cur_ref):
        T_cur_ref = T_cur_ref.matrix()
        h, w = current.shape
        a = (w - 1) / 2.0 * self.res
        b = (h - 1) / 2.0 * self.res
        c, s = T_cur_ref[0, 0], T_cur_ref[1, 0]
        tx, ty = T_cur_ref[0, 3], T_cur_ref[1, 3]
        # Normalized pixel coordinates of the reference sampled by each current pixel
        # (x up the rows, y along the columns, origin at the image centre)
        theta = torch.tensor([[[c, s * b / a, (s * tx - c * ty) / a],
                               [-s * a / b, c, (c * tx + s * ty) / b]]], dtype=torch.float32, device=self.device)
        grid = F.affine_grid(theta, (1, 1, h, w), align_corners=True)
        warped = F.grid_sample(self.ref.view(1, 1, h, w), grid, mode='bilinear', padding_mode='border',
                               align_corners=True)[0, 0]
        return float((warped * current).sum() / self.ref_energy) if self.ref_energy > 1e-9 else 1.0

    def step(self, t_us, xy_theta, local_map_u8, res, local_map_np=None):
        """local_map_u8: 8-bit local map (torch tensor or numpy array) at the scan time, with
        pose xy_theta in the DRO frame. local_map_np: the same as a numpy array, written as
        the submap image when png_dir is set. Returns True if a submap was created."""
        T = poseTransform(*xy_theta)
        if self.T_last_vertex is not None:
            trans, rot = vecNorms(self.robotMotion(self.T_last_vertex, T))
            if trans < self.opts['vertex_max_translation'] and rot < self.opts['vertex_max_rotation']:
                return False
        self.T_last_vertex = T
        if not torch.is_tensor(local_map_u8):
            local_map_u8 = torch.from_numpy(np.ascontiguousarray(local_map_u8))

        create = self.ref is None or self.ref.shape != local_map_u8.shape
        current = None
        if not create:
            trans, rot = vecNorms(self.robotMotion(self.T_ref, T))
            if trans >= self.opts['max_translation'] or rot >= self.opts['max_rotation']:
                create = True
            else:
                current = self.blur(local_map_u8)
                create = self.score(current, inverse(T) @ self.T_ref) < self.opts['min_registration_score']

        if create:
            self.ref = current if current is not None else self.blur(local_map_u8)
            self.ref_energy = float((self.ref * self.ref).sum())
            self.res = res
            self.T_ref = T
            if self.png_dir is not None:
                png = os.path.join(self.png_dir, f'{t_us}.png')
                if local_map_np is None:
                    local_map_np = local_map_u8.cpu().numpy()
                self.image_writer.write(os.path.join(self.seq_dir, png), local_map_np)
            else:
                png = os.path.join('local_maps', f'{t_us}.png')
            self.submap_file.write(f'{self.nb_submaps} {t_us} {xy_theta[0]:.10g} {xy_theta[1]:.10g} '
                                   f'{xy_theta[2]:.10g} {png}\n')
            self.submap_file.flush()
            self.nb_submaps += 1

        self.vertex_file.write(f'{t_us} {xy_theta[0]:.10g} {xy_theta[1]:.10g} {xy_theta[2]:.10g} '
                               f'{self.nb_submaps - 1}\n')
        self.vertex_file.flush()
        self.nb_vertices += 1
        return create
