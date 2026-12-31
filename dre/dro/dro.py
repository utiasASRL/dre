import os

import torch
import numpy as np
from dro_motion_models import ConstBodyVelGyro, ConstVelConstW


kDefaultDroOpts = {
    'estimation': {
        'use_gyro': True,
        'estimate_gyro_bias': False,
        'estimate_vy_bias': False,
        'vy_bias_prior': 0.0,
        'T_axle_radar': np.eye(4),
        # Gyro bias estimation on stops: once the estimated velocity has stayed below
        # gyro_bias_max_vel (m/s) for at least gyro_bias_min_stop (s), the bias is the mean
        # gyro over the last gyro_bias_max_stop (s) at most of the stop, without its first
        # gyro_bias_trim_start (s) (deceleration) and last gyro_bias_trim_end (s) (the vehicle
        # can yaw at standstill, e.g. steering, before the velocity estimate sees it move).
        # The window is only used if it is steady: no gyro_bias_steady_bin (s) bin's mean
        # deviates from the median of the bins' means by more than gyro_bias_max_dev (rad/s).
        # Its linear trend must also change the yaw rate by less than gyro_bias_max_drift (rad/s) over
        # the window (vehicle still settling after a turn).
        # The stop that the sequence starts with (the vehicle has not moved yet) is different: the
        # vehicle is already settled, so gyro_bias_min_stop_start (s) is enough, nothing is trimmed at its
        # beginning, and the trend is not checked (too noisy on such short windows).
        # The bias is then kept constant until the next stop.
        'gyro_bias_max_vel': 0.1,
        'gyro_bias_min_stop': 6.0,
        'gyro_bias_min_stop_start': 4.0,
        'gyro_bias_max_stop': 13.0,
        'gyro_bias_trim_start': 1.0,
        'gyro_bias_trim_end': 2.0,
        'gyro_bias_steady_bin': 0.5,
        'gyro_bias_max_dev': 8.7e-4,  # 0.05 deg/s
        'gyro_bias_max_drift': 5.2e-4,  # 0.03 deg/s
        # Also estimate the position at the beginning of the scan (a correction of the end of the previous
        # scan's estimate) in the joint registration, so that the scans after a bad estimate can correct it.
        # Prior: a correction of 0.1 m costs position_prior times the direct cost at the prediction (quadratic).
        # Mostly of use with Doppler: without it, the velocity can already compensate for part of the position
        'position_state': True,
        'position_prior': 0.005,
        # Rejection of the Doppler sectors inconsistent with the ego-motion (e.g. moving vehicles)
        'doppler_outlier_rejection': False,
        'doppler_outlier_tol_vel': 2.6,
        # Fade-out of the Doppler cost at low speed, where it carries little information
        # and is biased towards zero: in the joint Doppler + direct registration, the
        # Doppler cost is weighted by 0 below doppler_fade_min_vel (m/s) of predicted
        # speed, 1 above doppler_fade_max_vel, linearly in between (both 0: no fade-out).
        # Replaced by doppler.static_mask, and can diverge with position_state
        'doppler_fade_min_vel': 0.0,
        'doppler_fade_max_vel': 0.0,
    },
    'gp': {
        'lengthscale_az': 2.0,
        'lengthscale_range': 4.0,
        'sz': 0.6,
    },
    'radar': {
        'del_f': 893.0e6,
        'ft': 76.04e9,
        'meas_freq': 1600.0,
        'beta_corr_fact': 0.944,
        # Factor for each range resolution (m) as {resolution: factor}, used instead of beta_corr_fact (for the
        # datasets recorded with several radars). A scan whose resolution is not in the table is an error
        'beta_corr_fact_by_resolution': None,
        'range_offset': -0.31,
        'nb_azimuths': None,
        'resolution': None,
        'doppler_enabled': None,
    },
    'direct': {
        'min_range': 4.0,
        'max_range': 70.0,
        'local_map_res': 0.1,
        'max_local_map_range': 120.0,
        'local_map_update_alpha': 0.1,
        # Speed (m/s) up to which the local map update weight grows linearly from 0 to
        # 'local_map_update_alpha' (constant weight if 0)
        'local_map_alpha_ramp_vel': 0.0,
        # With Doppler, use the Doppler GP-smoothed up/down-chirp images (each azimuth from its
        # own chirp) for the direct cost and the local map instead of the raw scan
        'gp_intensity': False,
    },
    'doppler': {
        'min_range': 4.0,
        'max_range': 200.0,
        # Mask of the Doppler returns that are not static: a second local map, averaged slowly (update rate
        # static_map_alpha), keeps the mean intensity seen at each place. The Doppler points are weighted from
        # 0 where it is below static_mask_low to 1 above static_mask_high (intensities normalised in [0, 1]).
        # Full effect below static_mask_min_vel (m/s) of predicted speed, none above static_mask_max_vel,
        # linearly in between (both 0: full effect at all speeds).
        # The mask is also faded out when it would leave too little of the Doppler signal: full effect if it keeps
        # more than static_mask_max_kept of it, none below static_mask_min_kept (both 0: disabled)
        'static_mask': True,
        'static_map_alpha': 0.01,
        'static_mask_low': 0.2,
        'static_mask_high': 0.4,
        'static_mask_min_vel': 2.0,
        'static_mask_max_vel': 5.0,
        'static_mask_min_kept': 0.2,
        'static_mask_max_kept': 0.3,
    },
    'solver': {
        'nb_iter': 250,
        'cost_tol': 1e-6,
        'step_tol': 1e-5,
    },
    'log': {
        'save_local_maps': False,
        'save_cumulative_image': False,
        'save_diagnostics': False,
    },
}


# Normalised Gaussian kernel (as torchvision's gaussian_blur)
def gaussianKernel1d(size, sigma):
    x = torch.linspace(-(size - 1) * 0.5, (size - 1) * 0.5, steps=size, dtype=torch.float32)
    pdf = torch.exp(-0.5 * (x / sigma).pow(2))
    return pdf / pdf.sum()


kRangeBlurKernel = [gaussianKernel1d(9, 3.0).tolist()]
kMapBlurKernel = (gaussianKernel1d(3, 0.8).unsqueeze(-1) * gaussianKernel1d(3, 0.8)).tolist()


# Correlation of the padded image with a (kernel_h, kernel_w) kernel: out[..., i, j] = sum_ab k[a][b] padded[..., i+a, j+b]
def shiftedSum(padded, kernel, out_h, out_w, kernel_h, kernel_w):
    out = None
    for a in range(kernel_h):
        for b in range(kernel_w):
            term = kernel[a][b] * padded[..., a:a + out_h, b:b + out_w]
            out = term if out is None else out + term
    return out


# Gaussian blur along the range axis (kernel 9, sigma 3, reflect padding) of an (..., A, R) image
def blurRange(img):
    padded = torch.nn.functional.pad(img, (4, 4), mode='reflect')
    return shiftedSum(padded, kRangeBlurKernel, img.shape[-2], img.shape[-1], 1, 9)


# Gaussian blur (kernel 3x3, sigma 0.8, reflect padding) of an (H, W) image
def blurMap(img):
    padded = torch.nn.functional.pad(img.unsqueeze(0), (1, 1, 1, 1), mode='reflect')[0]
    return shiftedSum(padded, kMapBlurKernel, img.shape[0], img.shape[1], 3, 3)


# Correlation of the (H, W) image with a (kh, kw) kernel tensor, zero padding, first out_h rows
def conv2dRows(img, kernel, pad_h, pad_w, out_h):
    padded = torch.nn.functional.pad(img, (pad_w, pad_w, pad_h, pad_h))
    return shiftedSum(padded, kernel, out_h, img.shape[1], kernel.shape[0], kernel.shape[1])


# Bilinear interpolation of the image im at the coordinates az_r (..., 2): azimuth (rows), range (columns)
def bilinearInterpolation(im, az_r):
    az = torch.clamp(az_r[..., 0], 0, im.shape[0]-1)
    r = torch.clamp(az_r[..., 1], 0, im.shape[1]-1)
    az0 = torch.clamp(torch.floor(az_r[..., 0]).long(), 0, im.shape[0]-1)
    az1 = torch.clamp(torch.floor(az_r[..., 0]).long() + 1, 0, im.shape[0]-1)
    r0 = torch.clamp(torch.floor(az_r[..., 1]).long(), 0, im.shape[1]-1)
    r1 = torch.clamp(torch.floor(az_r[..., 1]).long() + 1, 0, im.shape[1]-1)

    Ia = im[az0, r0]
    Ib = im[az1, r0]
    Ic = im[az0, r1]
    Id = im[az1, r1]

    local_1_minus_r = r1.float() - r
    local_r = r - r0.float()
    local_1_minus_az = az1.float() - az
    local_az = az - az0.float()
    img_interp = (local_1_minus_az*local_1_minus_r*Ia + local_az*local_1_minus_r*Ib
                  + local_1_minus_az*local_r*Ic + local_az*local_r*Id)
    d_I_d_az = (Ib - Ia)*local_1_minus_r + (Id - Ic)*local_r
    d_I_d_r = (Ic - Ia)*local_1_minus_az + (Id - Ib)*local_az
    return img_interp, d_I_d_az, d_I_d_r


# Image (A, R) with the last row repeated after the first one (azimuth wrap-around for the interpolation)
def wrapRows(img):
    return torch.cat((img, img[0:1, :]), dim=0)


# Local map image expressed in a frame moved by the affine transform theta (1, 2, 3) of the normalised
# coordinates (align_corners=True): bilinear interpolation, with the image borders and outside at zero
def warpImage(img, theta):
    h, w = img.shape
    yn = torch.arange(h, device=img.device, dtype=torch.float32).unsqueeze(1) * (2.0 / (h - 1)) - 1.0
    xn = torch.arange(w, device=img.device, dtype=torch.float32).unsqueeze(0) * (2.0 / (w - 1)) - 1.0
    ix = (theta[0, 0, 0] * xn + theta[0, 0, 1] * yn + theta[0, 0, 2] + 1) * ((w - 1) / 2.0)
    iy = (theta[0, 1, 0] * xn + theta[0, 1, 1] * yn + theta[0, 1, 2] + 1) * ((h - 1) / 2.0)
    x0 = torch.floor(ix)
    y0 = torch.floor(iy)
    fx = ix - x0
    fy = iy - y0
    x0 = x0.long()
    y0 = y0.long()

    def tap(y, x):
        valid = (y >= 1) & (y <= h - 2) & (x >= 1) & (x <= w - 2)
        return torch.where(valid, img[y.clamp(0, h - 1), x.clamp(0, w - 1)], 0.0)

    return ((1 - fy) * ((1 - fx) * tap(y0, x0) + fx * tap(y0, x0 + 1))
            + fy * ((1 - fx) * tap(y0 + 1, x0) + fx * tap(y0 + 1, x0 + 1)))


# Local map moved to a new frame, and its blurred version with the same maximum
def moveAndBlurLocalMap(local_map, theta):
    local_map = warpImage(local_map, theta)
    blurred = blurMap(local_map)
    blurred = blurred * (torch.max(local_map) / torch.max(blurred))
    return local_map, blurred


# GP interpolation of the up and down chirp images (alternate azimuths), padded for the Doppler shifts:
# returns the padded even image, and the slope and value of the linear interpolation of the odd image
def dopplerImages(img, w_smooth, w_interp, size_az, size_range, padding):
    in_even = img[::2, :]
    in_odd = img[1::2, :]
    in_even = in_even - torch.mean(in_even)
    in_odd = in_odd - torch.mean(in_odd)
    pad_smooth = (w_smooth.shape[0]//2, w_smooth.shape[1]//2)
    pad_interp = (w_interp.shape[0]//2, w_interp.shape[1]//2)
    n_even = in_even.shape[0]
    n_odd = in_odd.shape[0]
    even_smooth = conv2dRows(in_even, w_smooth, *pad_smooth, n_even)
    even_interp = conv2dRows(in_even, w_interp, *pad_interp, n_even)
    odd_smooth = conv2dRows(in_odd, w_smooth, *pad_smooth, n_odd)
    odd_interp = conv2dRows(in_odd, w_interp, *pad_interp, n_odd)

    out_even = torch.zeros_like(img)
    out_odd = torch.zeros_like(img)
    out_even[::2, :] = even_smooth
    out_even[1:-1:2, :] = even_interp[1:, :]
    out_odd[::2, :] = odd_interp
    out_odd[1::2, :] = odd_smooth
    out_odd[-1, :] = 0

    out = torch.stack((out_even, out_odd))
    out = out - 2.0*torch.std(out, dim=2, keepdim=True)
    out = torch.clamp(out, min=0)
    out = blurRange(out)
    out = out / torch.max(out, dim=2, keepdim=True)[0]
    out = torch.nan_to_num(out, nan=0.0)
    out[:, :size_az, :] = 0
    out[:, -size_az:, :] = 0
    out[:, :, :size_range] = 0
    out[:, :, -size_range:] = 0

    out = torch.nn.functional.pad(out, (padding, padding))
    even_padded, odd_padded = out[0], out[1]
    odd_coeff = torch.zeros_like(odd_padded)
    odd_coeff[:, :-1] = odd_padded[:, 1:] - odd_padded[:, :-1]
    return even_padded, odd_coeff, odd_padded


# Intensity of each azimuth above its mean plus two standard deviations, blurred along the range and normalised
def normalisedIntensity(img):
    img = img - (torch.mean(img, dim=1, keepdim=True) + 2*torch.std(img, dim=1, keepdim=True))
    img = torch.clamp(img, min=0)
    img = blurRange(img)
    img = img / torch.max(img, dim=1, keepdim=True)[0]
    return torch.nan_to_num(img, nan=0.0)


# Doppler cost of each azimuth (K, A) for K shift offsets (same for all the azimuths) around the given
# per-azimuth shifts. The points are sorted by azimuth, az_counts (A,) points per azimuth
def dopplerOffsetCosts(shifts, offsets, az_ids, az_counts, bin_ids, odd_coeff, odd_bias, even_sparse):
    width = odd_coeff.shape[1]
    neg_shift = -(shifts.unsqueeze(0) + offsets.unsqueeze(1))
    shift_int = torch.floor(neg_shift)
    frac = (neg_shift - shift_int)[:, az_ids]
    bins = torch.clamp(bin_ids.unsqueeze(0) + shift_int.long()[:, az_ids], 0, width - 1)
    az = az_ids.unsqueeze(0)
    odd = frac * odd_coeff[az, bins] + odd_bias[az, bins]
    res = odd * even_sparse.unsqueeze(0)
    return torch.segment_reduce((res**3).T.contiguous(), 'sum', lengths=az_counts, axis=0).T


# Weight of each Doppler point (0 in the sectors whose best shift offset is further than tol from the
# prediction, sectors with little Doppler content ignored), and the number of valid and rejected sectors
def dopplerOutlierWeights(shifts, offsets, tol, sector_ids, nb_sectors, min_energy,
                          az_ids, az_counts, bin_ids, odd_coeff, odd_bias, even_sparse):
    costs = dopplerOffsetCosts(shifts, offsets, az_ids, az_counts, bin_ids, odd_coeff, odd_bias, even_sparse)
    sector_costs = torch.zeros((offsets.shape[0], nb_sectors), device=shifts.device).index_add_(1, sector_ids, costs)
    best_cost, best_idx = torch.max(sector_costs, dim=0)
    median = torch.nanmedian(torch.where(best_cost > 0, best_cost, torch.nan))
    valid = best_cost > min_energy * median
    outliers = valid & (torch.abs(offsets[best_idx]) > tol)
    weights = (~outliers)[sector_ids].float()[az_ids]
    return weights, torch.stack((valid.sum(), outliers.sum()))


# Fractional row index of the angles a, interpolated over the scan's measured row azimuths (not assumed
# evenly spaced); index A (the row count) is row 0 again
def azimuthIndex(a, azimuths):
    two_pi = 2.0 * torch.pi
    rel = torch.cummax(torch.remainder(azimuths - azimuths[0], two_pi), dim=0).values
    rel = torch.cat((rel, rel.new_full((1,), two_pi)))
    a = torch.remainder(a - azimuths[0], two_pi).contiguous()
    k = torch.clamp(torch.searchsorted(rel, a, right=True) - 1, 0, azimuths.shape[0] - 1)
    lo = rel[k]
    return k.float() + (a - lo) / torch.clamp(rel[k + 1] - lo, min=1e-6)


# Polar coordinates (azimuth index, range bin) of the raw scan sampled by each cell of the undistorted
# polar grid. pos_x, pos_y and rot (A, 1) give the pose of each raw azimuth in the undistorted frame
def undistortionCoords(azimuths, ranges, pos_x, pos_y, rot, nb_steps, res):
    nb_az = azimuths.shape[0]
    c_az = torch.cos(azimuths).unsqueeze(1)
    s_az = torch.sin(azimuths).unsqueeze(1)
    x = c_az * ranges.unsqueeze(0)
    y = s_az * ranges.unsqueeze(0)
    cell_x, cell_y, cell_rot = pos_x, pos_y, rot
    # Each cell is measured at the time of the raw row it falls in: the pose is re-evaluated at that row
    for i in range(nb_steps + 1):
        c_rot = torch.cos(cell_rot)
        s_rot = torch.sin(cell_rot)
        x_trans = x * c_rot - y * s_rot + cell_x
        y_trans = x * s_rot + y * c_rot + cell_y
        polar_az = azimuthIndex(torch.atan2(y_trans, x_trans), azimuths)
        if i < nb_steps:
            idx = polar_az.clamp(0, nb_az - 1)
            i0 = torch.floor(idx).long()
            i1 = torch.clamp(i0 + 1, max=nb_az - 1)
            f = idx - i0.float()
            cell_x = pos_x.reshape(-1)[i0] * (1 - f) + pos_x.reshape(-1)[i1] * f
            cell_y = pos_y.reshape(-1)[i0] * (1 - f) + pos_y.reshape(-1)[i1] * f
            cell_rot = rot.reshape(-1)[i0] * (1 - f) + rot.reshape(-1)[i1] * f
    polar_r = torch.sqrt(x_trans**2 + y_trans**2)
    return torch.stack((polar_az, (polar_r - (res/2.0)) / res), dim=2)


# Undistorted polar image of the scan: each azimuth shifted along the range by its Doppler shift,
# then resampled at the undistortion coordinates
def undistortedPolar(intensity, per_line_shift, coords):
    shift_int = torch.floor(per_line_shift).long()
    shift_frac = (per_line_shift - shift_int.float()).unsqueeze(1)
    r_0 = torch.arange(intensity.shape[1], device=intensity.device).unsqueeze(0) + shift_int.unsqueeze(1)
    r_1 = torch.clamp(r_0 + 1, 0, intensity.shape[1]-1)
    r_0 = torch.clamp(r_0, 0, intensity.shape[1]-1)
    rows = torch.arange(intensity.shape[0], device=intensity.device).unsqueeze(1)
    shifted = (1 - shift_frac) * intensity[rows, r_0] + shift_frac * intensity[rows, r_1]
    shifted = wrapRows(shifted)
    return bilinearInterpolation(shifted, coords)[0], shifted


# Polar image (A, R) resampled on the local map grid, with the local map pixels' polar coordinates (azimuth, range)
def polarToLocalMap(polar, local_map_polar, azimuths, res):
    az = azimuthIndex(local_map_polar[:, :, 0], azimuths)
    r = (local_map_polar[:, :, 1] - (res/2.0)) / res
    return bilinearInterpolation(wrapRows(polar), torch.stack((az, r), dim=2))[0]


# Local map with the polar image of the scan projected and fused in it
def fuseLocalMap(local_map, polar, local_map_polar, azimuths, res, alpha, first):
    update = polarToLocalMap(polar, local_map_polar, azimuths, res)
    if first:
        return update
    return (1 - alpha) * local_map + alpha * update


# Same for the local map and the static map (2, H, W). Channel 0 of the static map is the running average of the
# scans with the (low) alpha static_alpha, channel 1 the same average of ones: their ratio is the mean intensity
# of the cell since it entered the map
def fuseLocalAndStaticMaps(local_map, static_map, polar, local_map_polar, azimuths, res, alpha, static_alpha, first):
    update = polarToLocalMap(polar, local_map_polar, azimuths, res)
    static_map = (1 - static_alpha) * static_map + static_alpha * torch.stack((update, torch.ones_like(update)))
    if first:
        return update, static_map
    return (1 - alpha) * local_map + alpha * update, static_map


# Static map moved to a new frame, and its mean intensity: maximum over a (2 radius + 1)^2 window, -1 in the
# unknown cells (channel 1 below min_weight)
def moveStaticMap(static_map, theta, min_weight, radius):
    static_map = torch.stack((warpImage(static_map[0], theta), warpImage(static_map[1], theta)))
    mean = static_map[0] / torch.clamp(static_map[1], min=min_weight)
    size = 2 * radius + 1
    mean = torch.nn.functional.max_pool2d(mean[None, None], (size, 1), 1, (radius, 0))
    mean = torch.nn.functional.max_pool2d(mean, (1, size), 1, (0, radius))[0, 0]
    return static_map, torch.where(static_map[1] >= min_weight, mean, -1.0)


# Local map moved to the scan timestamp, as an 8-bit image
def localMapImage(local_map, theta):
    return (warpImage(local_map, theta).clip(0, 1) * 255.0).to(torch.uint8)


# Cumulative returns of the scan on the local map grid at the scan timestamp, as an 8-bit image
def cumulativeImage(shifted, coords, local_map_polar, azimuths, res, theta):
    polar_cumulative = bilinearInterpolation(torch.cumsum(shifted, dim=1), coords)[0]
    cumulative = polarToLocalMap(polar_cumulative, local_map_polar, azimuths, res)
    return warpImage(cumulative, theta).clamp(0, 255).to(torch.uint8)


class Dro():
    def __init__(self, opts, node):
        torch.set_float32_matmul_precision('high')
        self.node = node
        with torch.no_grad():
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.initialized = False
            self.opts = opts

            # Some hardcoded parameters
            self.kImgPadding = 200
            self.kUndistortionSteps = 1
            self.gp_intensity = bool(opts['direct']['gp_intensity'])
            self.kOptFirstStep = 0.1
            # Unit (m) of the position in the state
            self.kPositionScale = 0.1
            # Until the vehicle has moved, it is considered stopped below this factor times
            # gyro_bias_max_vel and within this distance (m) of the first scan: the estimates of a
            # vehicle parked at the start are noisier, and a single one must not end the stop
            self.kStartStopVelFactor = 2.0
            self.kStartStopMaxDist = 0.5

            # Load the motion model
            self.use_gyro = opts['estimation']['use_gyro']
            self.position_state = bool(opts['estimation']['position_state'])
            self.position_prior = float(opts['estimation']['position_prior'])
            motion_model = ConstBodyVelGyro if self.use_gyro else ConstVelConstW
            self.motion_model = motion_model(device=self.device,
                                             position_scale=self.kPositionScale if self.position_state else 0.0)

            self.offset = opts['radar']['range_offset']

            # Read the estimation options about the biases
            self.estimate_gyro_bias = opts['estimation']['estimate_gyro_bias']
            self.estimate_vy_bias = opts['estimation']['estimate_vy_bias']

            self.save_local_maps = opts['log']['save_local_maps']
            self.save_cumulative_image = opts['log']['save_cumulative_image']

            # Rejection of the Doppler sectors inconsistent with the ego-motion (e.g. moving vehicles)
            self.doppler_outlier_rejection = bool(opts['estimation']['doppler_outlier_rejection'])
            # Max radial velocity difference (m/s) between a sector and the prediction to be kept
            self.doppler_outlier_tol_vel = float(opts['estimation']['doppler_outlier_tol_vel'])
            # Search range of the radial velocity of each sector around the prediction (m/s)
            self.kDopplerOutlierMaxVel = 7.0
            if self.doppler_outlier_tol_vel >= self.kDopplerOutlierMaxVel:
                raise ValueError(f"'estimation.doppler_outlier_tol_vel' must be lower than {self.kDopplerOutlierMaxVel} m/s")
            # Angular width of the sectors (deg)
            self.kDopplerOutlierSectorDeg = 7.2
            # Sectors with a peak Doppler cost below this fraction of the median are ignored (no Doppler content)
            self.kDopplerOutlierMinEnergy = 0.1
            # Resolution of the search (bins)
            self.kDopplerOutlierShiftStep = 0.5

            # Fade-out of the Doppler cost at low speed (weight of the Doppler cost of the
            # current scan in the joint registration)
            self.doppler_fade_min_vel = float(opts['estimation']['doppler_fade_min_vel'])
            self.doppler_fade_max_vel = float(opts['estimation']['doppler_fade_max_vel'])
            if self.doppler_fade_max_vel < self.doppler_fade_min_vel:
                raise ValueError("'estimation.doppler_fade_max_vel' must not be lower than 'estimation.doppler_fade_min_vel'")

            # Initialise the GP parameters
            self.l_az = float(opts['gp']['lengthscale_az'])
            self.l_range = float(opts['gp']['lengthscale_range'])
            self.size_az = int(self.l_az)
            self.size_range = int(self.l_range)

            # Radar parameters (for the doppler and convolution)
            self.df_dt = float(opts['radar']['del_f']) * float(opts['radar']['meas_freq'])
            self.radar_centre_freq = float(opts['radar']['ft']) + float(opts['radar']['del_f'])/2.0

            # Prepare the local_map
            local_map_res = float(opts['direct']['local_map_res'])
            max_local_map_range = float(opts['direct']['max_local_map_range'])
            local_map_size = int(max_local_map_range/local_map_res)*2 + 1
            self.local_map_size = local_map_size
            temp_x = (torch.arange(-local_map_size//2, local_map_size//2, 1, device=self.device) + 1) * local_map_res
            X = -temp_x.unsqueeze(0).T.repeat(1, local_map_size)
            Y = temp_x.unsqueeze(0).repeat(local_map_size, 1)
            self.local_map_res = local_map_res
            self.local_map_center = float(int(max_local_map_range/local_map_res))
            # Scale of the normalised coordinates of the local map (for grid_sample)
            self.local_map_grid_scale = 1.0 / (local_map_res * self.local_map_center)
            self.local_map_polar = torch.stack((torch.atan2(Y, X), torch.sqrt(X**2 + Y**2)), dim=2).float()

            self.alpha = float(opts['direct']['local_map_update_alpha'])
            self.alpha_ramp_vel = float(opts['direct']['local_map_alpha_ramp_vel'])
            if self.alpha_ramp_vel < 0.0:
                raise ValueError("'direct.local_map_alpha_ramp_vel' must not be negative")
            # Tensor so that a weight changing every scan does not recompile the fusion
            self.alpha_t = torch.tensor(self.alpha, device=self.device)

            # Static map and mask of the Doppler returns that are not static
            self.static_mask = bool(opts['doppler']['static_mask'])
            self.static_alpha = float(opts['doppler']['static_map_alpha'])
            self.static_low = float(opts['doppler']['static_mask_low'])
            self.static_high = float(opts['doppler']['static_mask_high'])
            if self.static_mask and not 0.0 < self.static_alpha <= 1.0:
                raise ValueError("'doppler.static_map_alpha' must be in (0, 1]")
            if self.static_high <= self.static_low:
                raise ValueError("'doppler.static_mask_high' must be higher than 'doppler.static_mask_low'")
            self.static_min_vel = float(opts['doppler']['static_mask_min_vel'])
            self.static_max_vel = float(opts['doppler']['static_mask_max_vel'])
            if self.static_max_vel < self.static_min_vel:
                raise ValueError("'doppler.static_mask_max_vel' must not be lower than 'doppler.static_mask_min_vel'")
            self.static_min_kept = float(opts['doppler']['static_mask_min_kept'])
            self.static_max_kept = float(opts['doppler']['static_mask_max_kept'])
            if self.static_max_kept <= self.static_min_kept and self.static_max_kept > 0.0:
                raise ValueError("'doppler.static_mask_max_kept' must be higher than 'doppler.static_mask_min_kept'")
            # Motion during a scan (m) from which the static map is updated at the full rate (less motion: less
            # update, down to none at standstill)
            self.kStaticMapMinMotion = 0.5
            # The cells seen in fewer scans than this (with motion) are unknown, and not masked
            kStaticMinScans = 8
            self.static_min_weight = 1.0 - (1.0 - self.static_alpha) ** (kStaticMinScans - 0.5)
            # Tolerance (m) on the position of the static returns
            kStaticMaskRadius = 0.6
            self.static_radius = int(round(kStaticMaskRadius / local_map_res))

            self.max_range_local_map = np.sqrt(2)*max_local_map_range

            self.inf = torch.tensor(np.inf, device=self.device)

            self.compileCallables()

            self.resetState()
            if opts['radar']['nb_azimuths'] is not None and opts['radar']['resolution'] is not None and opts['radar']['doppler_enabled'] is not None:
                self.warmup()
                self.resetState()


    # State of the odometry before the first scan
    def resetState(self):
        self.timestamps = None
        self.state_init = self.motion_model.getInitialState()
        self.state_host = self.state_init.cpu().numpy()
        self.current_rot = 0.0
        self.current_pos = np.zeros(2)
        self.local_map = torch.zeros((self.local_map_size, self.local_map_size), device=self.device)
        self.local_map_blurred = None
        self.static_map = None
        self.static_mean = None
        if self.static_mask:
            self.static_map = torch.zeros((2, self.local_map_size, self.local_map_size), device=self.device)
        self.step_counter = 0
        self.vy_bias = self.opts['estimation']['vy_bias_prior']
        self.doppler_weight = 1.0
        self.doppler_az_weight_sparse = None
        self.outlier_stats = None
        self.nb_doppler_residuals = 0
        self.nb_direct_residuals = 0
        self.warming_up = False
        if self.initialized:
            self.initialize(self.radar_info)


    def compileCallables(self):
        if os.environ.get("DRO_COMPILE_DEBUG", "0") == "1":
            try:
                import torch._logging as torch_logging
                torch_logging.set_logs(recompiles=True, guards=True, dynamic=True)
            except Exception:
                self.node.get_logger().warning("DRO_COMPILE_DEBUG enabled but torch._logging.set_logs is unavailable")
        # Fixed shapes (scan and local map) except for the functions of the sparse points
        self.dopplerImages = torch.compile(dopplerImages)
        self.normalisedIntensity = torch.compile(normalisedIntensity)
        self.moveAndBlurLocalMap = torch.compile(moveAndBlurLocalMap)
        self.warpImage = torch.compile(warpImage)
        self.undistortionCoords = torch.compile(undistortionCoords)
        self.undistortedPolar = torch.compile(undistortedPolar)
        self.polarToLocalMap = torch.compile(polarToLocalMap)
        self.fuseLocalMap = torch.compile(fuseLocalMap)
        self.fuseLocalAndStaticMaps = torch.compile(fuseLocalAndStaticMaps)
        self.moveStaticMap = torch.compile(moveStaticMap)
        self.localMapImage = torch.compile(localMapImage)
        self.cumulativeImage = torch.compile(cumulativeImage)
        self.dopplerOutlierWeights = torch.compile(dopplerOutlierWeights, dynamic=True)
        self.solverIteration = torch.compile(self.solverIteration, dynamic=True)
        self.directCost = torch.compile(self.directCost, dynamic=True)


    # Runs a few synthetic scans so that the compilation happens during initialisation
    def warmup(self):
        opts = self.opts
        nb_az = int(opts['radar']['nb_azimuths'])
        res = float(opts['radar']['resolution'])
        self.radar_info = {'resolution': res, 'chirps': [0, 1] if opts['radar']['doppler_enabled'] else [0, 0]}
        self.initialize(self.radar_info)
        max_range = max(float(opts['doppler']['max_range']), float(opts['direct']['max_range']), self.max_range_local_map)
        nb_bins = int((max_range + abs(self.offset)) / res) + 2
        rng = np.random.default_rng(0)
        polar = (rng.random((nb_az, nb_bins)) * (rng.random((nb_az, nb_bins)) > 0.9)).astype(np.float32)
        if opts['radar']['doppler_enabled']:
            chirps = np.tile(np.array([0, 255], dtype=np.uint8), (nb_az + 1) // 2)[:nb_az]
        else:
            chirps = np.full(nb_az, 255, dtype=np.uint8)
        t0 = 1_000_000_000
        scan_duration = 250000
        imu_times = np.arange(t0 - 1_000_000, t0 + 5 * scan_duration, 5000, dtype=np.int64)
        imu_data = [{'timestamp': t, 'angular_velocity': np.zeros(3)} for t in imu_times]
        self.warming_up = True
        for k in range(3):
            times = t0 + k * scan_duration + np.arange(nb_az, dtype=np.int64) * (scan_duration // nb_az)
            scan = {'polar': polar, 'azimuths': np.linspace(0, 2*np.pi, nb_az, endpoint=False).astype(np.float32),
                    'timestamps': times, 'resolution': res, 'chirps': chirps, 'timestamp': np.int64(times[nb_az // 2])}
            self.odometryStep(scan, imu_data)
        if self.use_doppler:
            self.solve(self.state_init, self.opts['solver']['nb_iter'], self.opts['solver']['cost_tol'],
                       self.opts['solver']['step_tol'], doppler_only=True)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()


    # Copy of a host array to the device, without waiting for the device
    def toDevice(self, array):
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        if self.device.type == 'cuda':
            return tensor.pin_memory().to(self.device, non_blocking=True)
        return tensor


    # Affine transform (normalised coordinates) of the local map moved to the pose (pos, rot) of its current frame
    def localMapTheta(self, pos, rot):
        c_rot = np.cos(np.float32(rot))
        s_rot = np.sin(np.float32(rot))
        scale = np.float32(self.local_map_grid_scale)
        theta = np.array([[[c_rot, -s_rot, np.float32(pos[1]) * scale],
                           [s_rot, c_rot, -np.float32(pos[0]) * scale]]], dtype=np.float32)
        return self.toDevice(theta)


    def odometryStep(self, radar_data, imu_data):
        with torch.no_grad():
            if self.initialized == False:
                self.initialize(radar_data)
            elif not np.isclose(radar_data['resolution'], self.res, rtol=0.0, atol=1e-9):
                # Initialized (warm-up) from the config's resolution, but the scans carry their
                # own (e.g. a per-sequence calibrated value): everything range-related has to
                # be rebuilt, or the scans would be read with two different resolutions
                self.node.get_logger().warning(
                    f"Radar resolution {radar_data['resolution']} differs from the one DRO was "
                    f"initialized with ({self.res}): re-initializing")
                self.initialize(radar_data)
            # Prepare the radar data from the input
            timestamps = np.asarray(radar_data['timestamps'], dtype=np.int64).reshape(-1)
            azimuths = radar_data['azimuths']
            polar_image = radar_data['polar']
            res = radar_data['resolution']

            # Dirty way to account for the offset
            offset = self.offset / res
            if offset > 0:
                polar_image = np.concatenate((np.zeros((polar_image.shape[0], int(np.round(offset))), dtype=polar_image.dtype), polar_image), axis=1)
            elif offset < 0:
                polar_image = polar_image[:, int(np.round(-offset)):]

            self.clampRangeToData(polar_image.shape[1])

            # Prepare the chirp direction
            self.chirp_up = bool(radar_data['chirps'][0] == 0)

            # Prepare the timestamps
            scan_duration = int(timestamps[-1] - timestamps[0])
            if self.timestamps is None:
                last_scan_time = int(timestamps[0]) - scan_duration
            else:
                last_scan_time = int(self.timestamps[0])
            self.timestamps = timestamps
            delta_time = (int(timestamps[0]) - last_scan_time) * 1e-6
            self.delta_time = delta_time

            # Small radar drop out (missing scan(s)): the time origin of the current scan is set to
            # one scan duration after the beginning of the previous one
            drop = delta_time > 1.5 * scan_duration * 1e-6
            if drop:
                self.node.get_logger().warning(f"Large time between radar scans detected: {delta_time:.3f}s")
            scan_t0 = (last_scan_time + scan_duration) if drop else int(timestamps[0])

            # Pose at the beginning of the current scan
            if self.step_counter > 0:
                frame_pos, frame_rot = self.motion_model.getPosRotSingleHost(self.state_host, scan_t0)
                c, s = np.cos(self.current_rot), np.sin(self.current_rot)
                self.current_pos = self.current_pos + np.array([[c, -s], [s, c]]) @ frame_pos.astype(np.float64)
                self.current_rot = self.current_rot + float(frame_rot)
                move_theta = self.localMapTheta(frame_pos, frame_rot)
                # The position correction is part of the pose above: none predicted for this scan
                if self.position_state:
                    self.state_init[2:4] = 0.0

            # Motion model of the scan from the IMU data
            if self.use_gyro:
                self.motion_model.setGyroData(
                    gyro_time = np.array([imu['timestamp'] for imu in imu_data]),
                    gyro_yaw = np.array([imu['angular_velocity'][2] for imu in imu_data]) - self.gyr_bias
                )
            self.motion_model.setTime(timestamps, scan_t0)

            # Weight of the Doppler cost from the predicted speed (fade-out at low speed)
            predicted_speed = float(np.linalg.norm(self.state_host[:2]))
            self.doppler_weight = self.dopplerWeight(predicted_speed)
            # Solver parameters of the joint and the Doppler only registrations (see costFunctionAndJacobian)
            chirp_sign = 1.0 if self.chirp_up else -1.0
            solver_params = self.toDevice(np.array([[self.vy_bias, self.doppler_weight ** (1.0 / 3.0), chirp_sign],
                                                    [0.0, 1.0, chirp_sign]], dtype=np.float32))
            self.solver_params_doppler_only = solver_params[1]
            solver_params = solver_params[0]

            # Scan on the device (only the range bins used)
            nb_cols = max(self.max_range_idx + 1, self.max_id, self.max_range_idx_direct)
            polar = torch.from_numpy(np.ascontiguousarray(polar_image[:, :nb_cols], dtype=np.float32)).to(self.device)
            self.azimuths = self.toDevice(np.asarray(azimuths, dtype=np.float32).reshape(-1))
            self.nb_azimuths = len(azimuths)
            dirs = torch.stack((torch.cos(self.azimuths), torch.sin(self.azimuths)), dim=1)
            self.vel_to_bin_vec = self.vel_to_bin*dirs

            # Move the local map (fused up to the previous scan) to the beginning of the current scan
            if self.step_counter > 0:
                self.local_map, self.local_map_blurred = self.moveAndBlurLocalMap(self.local_map, move_theta)
                if self.static_mask and self.use_doppler:
                    self.static_map, self.static_mean = self.moveStaticMap(self.static_map, move_theta, self.static_min_weight,
                                                                           self.static_radius)

            ### Preparation for the doppler
            if self.use_doppler:
                w_smooth, w_interp = self.gp_weights
                self.temp_even_img, self.odd_coeff, self.odd_bias = self.dopplerImages(
                    polar[:, self.min_range_idx:(self.max_range_idx+1)], w_smooth, w_interp,
                    self.size_az, self.size_range, self.kImgPadding)
                ids = torch.nonzero(self.temp_even_img)
                self.doppler_az_ids_sparse = ids[:, 0]
                self.doppler_bin_vec_sparse = ids[:, 1]
                self.temp_even_img_sparse = self.temp_even_img[self.doppler_az_ids_sparse, self.doppler_bin_vec_sparse]

            ### Preparation for the direct cost
            nb_intensity_cols = max(self.max_id, self.max_range_idx_direct)
            if self.use_doppler and self.gp_intensity:
                width = self.max_range_idx + 1 - self.min_range_idx
                cols = slice(self.kImgPadding, self.kImgPadding + width)
                gp = torch.empty_like(self.odd_bias[:, cols])
                gp[::2] = self.temp_even_img[::2, cols]
                gp[1::2] = self.odd_bias[1::2, cols]
                self.polar_intensity = torch.zeros((self.nb_azimuths, max(nb_intensity_cols, self.max_range_idx + 1)),
                                                   device=self.device)
                self.polar_intensity[:, self.min_range_idx:self.max_range_idx + 1] = gp
                self.polar_intensity = self.polar_intensity[:, :nb_intensity_cols]
            else:
                self.polar_intensity = self.normalisedIntensity(polar[:, :nb_intensity_cols])
            ids = torch.nonzero(self.polar_intensity[:, self.min_range_idx_direct:self.max_range_idx_direct])
            self.direct_az_ids_sparse = ids[:, 0]
            self.direct_r_ids_sparse = ids[:, 1] + self.min_range_idx_direct
            self.polar_intensity_sparse = self.polar_intensity[self.direct_az_ids_sparse, self.direct_r_ids_sparse]
            self.direct_range_sparse = self.range_vec[self.direct_r_ids_sparse]
            # Sign of the Doppler shift correction of the range of each point (- for the even azimuths)
            if self.use_doppler:
                self.direct_range_sign = 1.0 - 2.0 * (self.direct_az_ids_sparse % 2 == 0).float()
            else:
                self.direct_range_sign = torch.full_like(self.polar_intensity_sparse, -1.0)

            ### Perform the optimisation
            # Reject the Doppler sectors inconsistent with the predicted ego-motion
            self.outlier_stats = None
            if self.use_doppler:
                self.doppler_az_weight_sparse = torch.ones_like(self.temp_even_img_sparse)
                if self.doppler_outlier_rejection and self.step_counter > 0:
                    self.updateDopplerOutliers(self.state_init, solver_params)
                # Remove the Doppler returns that are not static
                mask_strength = self.staticMaskStrength(predicted_speed) if self.static_mask and self.step_counter > 0 else 0.0
                if mask_strength > 0.0:
                    static_weights = self.staticWeights(self.state_init, solver_params)
                    # Fade the mask out if it leaves too little signal (e.g. applied at the wrong place because of a
                    # wrong prediction, which the registration then can't recover from)
                    if self.static_max_kept > 0.0:
                        energy = self.doppler_az_weight_sparse * self.temp_even_img_sparse.abs()
                        kept = (energy * static_weights).sum() / energy.sum().clamp(min=1e-9)
                        mask_strength = mask_strength * torch.clamp(
                            (kept - self.static_min_kept) / (self.static_max_kept - self.static_min_kept), 0.0, 1.0)
                    self.doppler_az_weight_sparse = self.doppler_az_weight_sparse * (1.0 - mask_strength * (1.0 - static_weights))

            result = self.solve(self.state_init, self.opts['solver']['nb_iter'], self.opts['solver']['cost_tol'],
                                self.opts['solver']['step_tol'], params=solver_params)
            result_host = result.cpu().numpy()

            # Update the vy bias if needed
            if self.use_doppler and self.estimate_vy_bias and np.linalg.norm(result_host[:2]) > 3.0:
                vel_doppler_only = self.solve(self.state_init, self.opts['solver']['nb_iter'], self.opts['solver']['cost_tol'], self.opts['solver']['step_tol'], doppler_only=True)[:2]

                vel_doppler_only = np.concatenate((vel_doppler_only.cpu().numpy(), [0]))
                T_axle_radar = self.opts['estimation']['T_axle_radar']
                if self.use_gyro:
                    # Get the average angular velocity between the first and last azimuth
                    gyro_data = np.mean([imu['angular_velocity'][2] for imu in imu_data])
                    gyro_data = T_axle_radar[:3, :3] @ np.array([0, 0, gyro_data])
                    axle_vel = T_axle_radar[:3, :3] @ vel_doppler_only + np.cross(gyro_data, T_axle_radar[3, :3])
                else:
                    axle_vel = T_axle_radar[:3, :3] @ vel_doppler_only
                vy = (T_axle_radar[:3,:3].T@(np.array([0, axle_vel[1], 0])))[1]
                self.vy_bias = 0.01 * vy + (0.99) * self.vy_bias

            # Update the gyro bias if needed
            if self.estimate_gyro_bias and self.step_counter > 0:
                motion_vel = result_host[:2]
                if self.position_state:
                    # The position correction can take part of a slow motion: count it, so that the vehicle
                    # creeping isn't taken for a stop
                    scan_time = (float(timestamps[-1]) - float(timestamps[0])) * 1e-6
                    motion_vel = motion_vel + self.motion_model.position_scale * result_host[2:4] / scan_time
                self.updateGyroBias(float(np.linalg.norm(motion_vel)), timestamps, imu_data)

            self.state_init = result.clone()
            self.state_host = result_host

            # Store the number of non-zero values effectively used by each cost function
            # (the size of the residual vectors of the registration)
            self.nb_doppler_residuals = int(self.temp_even_img_sparse.shape[0]) if self.use_doppler else 0
            self.nb_direct_residuals = int(self.polar_intensity_sparse.shape[0]) if self.step_counter > 0 else 0

            self.updateLocalMap(radar_data['timestamp'], res)

            self.step_counter += 1
            return result_host


    # Number of valid and rejected Doppler sectors of the last scan, or None
    @property
    def doppler_outlier_stats(self):
        if self.outlier_stats is None:
            return None
        valid, rejected = self.outlier_stats.tolist()
        return valid, rejected


    # Velocities (n, 2) with the lateral velocity bias (fully applied above 3 m/s, proportional to the
    # forward velocity below), and optionally their derivatives (n, 2, state_size)
    def biasedVelocities(self, velocities, vy_bias, d_vel_d_state=None):
        velocities = velocities.reshape((-1, 2))
        fast = velocities[:, 0] > 3.0
        vy = torch.where(fast, velocities[:, 1] + vy_bias, velocities[:, 1] + velocities[:, 0]*vy_bias/3.0)
        velocities = torch.stack((velocities[:, 0], vy), dim=1)
        if d_vel_d_state is None:
            return velocities
        d_vy = torch.where(fast.unsqueeze(-1), d_vel_d_state[:, 1, :], d_vel_d_state[:, 1, :] + vy_bias/3.0 * d_vel_d_state[:, 0, :])
        return velocities, torch.stack((d_vel_d_state[:, 0, :], d_vy), dim=1)


    # Per-azimuth Doppler shifts (in bins, with the chirp direction) for the given state, and
    # optionally their derivatives w.r.t. the state (A, state_size)
    def dopplerShifts(self, state, vy_bias, sign, with_jac=False):
        if with_jac:
            velocities, d_vel_d_state, pos, d_pos_d_state, rot, d_rot_d_state = self.motion_model.getVelPosRot(state, with_jac=True)
            velocities, d_vel_d_state = self.biasedVelocities(velocities, vy_bias, d_vel_d_state)
        else:
            velocities, pos, rot = self.motion_model.getVelPosRot(state, with_jac=False)
            velocities = self.biasedVelocities(velocities, vy_bias)
        shifts = (velocities[:, 0:1] * self.vel_to_bin_vec[:, 0:1] + velocities[:, 1:2] * self.vel_to_bin_vec[:, 1:2]).reshape(-1)
        if not with_jac:
            return sign * shifts
        d_shift_d_state = self.vel_to_bin_vec[:, 0:1] * d_vel_d_state[:, 0, :] + self.vel_to_bin_vec[:, 1:2] * d_vel_d_state[:, 1, :]
        return sign * shifts, sign * d_shift_d_state, pos, d_pos_d_state, rot, d_rot_d_state


    # Rejection of the Doppler sectors inconsistent with the predicted ego-motion (e.g. moving vehicles):
    # 1. Doppler cost of each angular sector for radial velocity offsets around the prediction, giving the
    #    best offset of each sector (the sectors with little Doppler content are ignored)
    # 2. The sectors whose best offset is more than 'doppler_outlier_tol_vel' m/s away from the prediction
    #    are removed from the Doppler cost of the scan
    def updateDopplerOutliers(self, state, params):
        nb_az = self.nb_azimuths
        if getattr(self, 'outlier_nb_az', None) != nb_az:
            sector_size = max(1, int(round(self.kDopplerOutlierSectorDeg / (360.0 / nb_az))))
            self.outlier_sector_ids = torch.div(torch.arange(nb_az, device=self.device), sector_size, rounding_mode='floor')
            self.outlier_nb_sectors = (nb_az - 1) // sector_size + 1
            self.outlier_nb_az = nb_az
        az_ids = self.doppler_az_ids_sparse
        shifts = self.dopplerShifts(state, params[0], params[2])
        self.doppler_az_weight_sparse, self.outlier_stats = self.dopplerOutlierWeights(
            shifts, self.outlier_offsets, self.doppler_outlier_tol_vel * self.vel_to_bin,
            self.outlier_sector_ids, self.outlier_nb_sectors, self.kDopplerOutlierMinEnergy,
            az_ids, torch.bincount(az_ids, minlength=nb_az), self.doppler_bin_vec_sparse, self.odd_coeff, self.odd_bias,
            self.temp_even_img_sparse)


    # Mean intensity of the static map at the Doppler points, with the predicted state (-1 where unknown)
    def staticIntensity(self, state, params):
        az_ids = self.doppler_az_ids_sparse
        shifts = self.dopplerShifts(state, params[0], params[2])
        _, pos, rot = self.motion_model.getVelPosRot(state, with_jac=False)
        # The points are in the even image: true range corrected as for the even azimuths of the direct cost
        ranges = ((self.doppler_bin_vec_sparse - self.kImgPadding + self.min_range_idx) * self.res + self.res / 2.0
                  - shifts[az_ids] * self.shift_to_range)
        angles = self.azimuths[az_ids] + rot.reshape(-1)[az_ids]
        pos = pos.reshape((-1, 2))
        x = ranges * torch.cos(angles) + pos[az_ids, 0]
        y = ranges * torch.sin(angles) + pos[az_ids, 1]
        row = torch.round(x / (-self.local_map_res) + self.local_map_center).long()
        col = torch.round(y / self.local_map_res + self.local_map_center).long()
        inside = (row >= 0) & (row < self.local_map_size) & (col >= 0) & (col < self.local_map_size)
        mean = self.static_mean[row.clamp(0, self.local_map_size - 1), col.clamp(0, self.local_map_size - 1)]
        return torch.where(inside, mean, -1.0)


    # Weight of each Doppler point from the static map: 0 where there is usually nothing (moving object), 1 where
    # there is usually a return, or where the map can't tell (not seen enough, or outside)
    def staticWeights(self, state, params):
        mean = self.staticIntensity(state, params)
        weights = torch.clamp((mean - self.static_low) / (self.static_high - self.static_low), 0.0, 1.0)
        return torch.where(mean < 0, 1.0, weights)


    # Strength of the static mask at the predicted speed: 1 below static_mask_min_vel, 0 above static_mask_max_vel,
    # linear in between (both 0: always 1)
    def staticMaskStrength(self, speed):
        if self.static_max_vel <= 0.0 or speed <= self.static_min_vel:
            return 1.0
        if speed >= self.static_max_vel:
            return 0.0
        return (self.static_max_vel - speed) / (self.static_max_vel - self.static_min_vel)


    # Number of non-zero values used by the last registration (size of the residual vectors)
    def getNbResiduals(self):
        return self.nb_doppler_residuals, self.nb_direct_residuals


    # Forces the max range indices to be within the available radar scan bins
    def clampRangeToData(self, nb_bins_available):
        if nb_bins_available == self.last_nb_bins_available:
            return
        self.last_nb_bins_available = nb_bins_available

        if self.max_range_idx_direct > nb_bins_available:
            self.max_range_idx_direct = nb_bins_available
            self.range_vec = torch.arange(self.max_range_idx_direct, device=self.device).float() * self.res + (self.res / 2.0)
            if self.min_range_idx_direct >= self.max_range_idx_direct:
                raise ValueError("'direct.min_range' is beyond the range covered by the radar scan "
                                  "once 'direct.max_range' is clamped to the available data; "
                                  "lower 'direct.min_range' and/or 'direct.max_range' in the config.")

        # The Doppler images use the bins [min_range_idx, max_range_idx] (inclusive)
        if self.max_range_idx > nb_bins_available - 1:
            self.max_range_idx = nb_bins_available - 1
            if self.min_range_idx >= self.max_range_idx:
                raise ValueError("'doppler.min_range' is beyond the range covered by the radar scan "
                                  "once 'doppler.max_range' is clamped to the available data; "
                                  "lower 'doppler.min_range' and/or 'doppler.max_range' in the config.")
        self.undistortion_ranges = torch.arange(self.max_range_idx, device=self.device).float() * self.res + (self.res*0.5)


    def isDopplerEnabled(self, radar_data):
        return radar_data['chirps'][0] != radar_data['chirps'][1]


    # Scale of the range correction for the vehicle's speed, for a radar with the given range resolution
    def betaCorrFact(self, res):
        table = self.opts['radar']['beta_corr_fact_by_resolution']
        if not table:
            return float(self.opts['radar']['beta_corr_fact'])
        # Tight tolerance: radars with different factors can have close resolutions
        for table_res, factor in table.items():
            if np.isclose(res, float(table_res), rtol=0.0, atol=1e-5):
                return float(factor)
        raise ValueError(f"No factor for the radar resolution {res} m in 'radar.beta_corr_fact_by_resolution' ({table})")


    def initialize(self, radar_data):
        with torch.no_grad():
            self.initialized = True
            self.radar_info = {'resolution': radar_data['resolution'], 'chirps': list(radar_data['chirps'][:2])}
            res = radar_data['resolution']
            self.res = res
            self.last_nb_bins_available = None
            self.radar_beta = self.betaCorrFact(res) * self.radar_centre_freq / self.df_dt
            self.vel_to_bin = 2*self.radar_beta / res

            self.max_range_idx_direct = int(np.floor(self.opts['direct']['max_range'] / res))
            self.min_range_idx_direct = int(np.ceil(self.opts['direct']['min_range'] / res))
            self.max_id = int(self.max_range_local_map / res)

            # Doppler shift to range
            self.shift_to_range = res / 2.0
            self.range_vec = torch.arange(self.max_range_idx_direct, device=self.device).float() * res + (res/2.0)

            self.use_doppler = self.isDopplerEnabled(radar_data)

            if self.use_doppler and (float(self.opts['doppler']['max_range']) < float(self.opts['direct']['max_range'])):
                self.node.get_logger().warning("Doppler max range is less than direct max range; setting the Doppler max range to the direct max range.")
                self.opts['doppler']['max_range'] = self.opts['direct']['max_range']

            # Prepare the GP convolutions for the image interlacing
            x = np.arange(-self.size_az, self.size_az+1)
            mask_smooth = x%2 == 0
            mask_interp = x%2 != 0
            x_smooth = x[mask_smooth].astype(np.float32)
            x_interp = x[mask_interp].astype(np.float32)
            y = np.arange(-self.size_range, self.size_range+1)
            XX_smooth, YY_smooth = np.meshgrid(x_smooth, y)
            XX_interp, YY_interp = np.meshgrid(x_interp, y)
            self.X_smooth = np.vstack((XX_smooth.T.flatten(), YY_smooth.T.flatten())).T
            self.X_interp = np.vstack((XX_interp.T.flatten(), YY_interp.T.flatten())).T

            sz = float(self.opts['gp']['sz'])
            n_smooth = self.X_smooth.shape[0]
            K_smooth = self.seKernel(self.X_smooth, self.X_smooth, self.l_az, self.l_range) + sz**2*np.eye(n_smooth)
            Kinv_smooth = np.linalg.inv(K_smooth)
            ks_smooth = self.seKernel(np.array([[0, 0]]), self.X_smooth, self.l_az, self.l_range)
            self.beta_smooth = (ks_smooth@Kinv_smooth).flatten()

            n_interp = self.X_interp.shape[0]
            K_interp = self.seKernel(self.X_interp, self.X_interp, self.l_az, self.l_range) + sz**2*np.eye(n_interp)
            Kinv_interp = np.linalg.inv(K_interp)
            ks_interp = self.seKernel(np.array([[0, 0]]), self.X_interp, self.l_az, self.l_range)
            self.beta_interp = (ks_interp@Kinv_interp).flatten()

            self.gp_weights = (
                torch.tensor(self.beta_smooth.reshape((len(x_smooth), len(y))).astype(np.float32), device=self.device),
                torch.tensor(self.beta_interp.reshape((len(x_interp), len(y))).astype(np.float32), device=self.device))

            # Doppler range bounds
            self.max_range_idx = int(np.floor(float(self.opts['doppler']['max_range']) / res))
            self.min_range_idx = int(np.ceil(float(self.opts['doppler']['min_range']) / res))
            self.undistortion_ranges = torch.arange(self.max_range_idx, device=self.device).float() * res + (res*0.5)

            # Radial velocity offsets (in bins) searched by the Doppler outlier rejection
            nb_steps = int(np.ceil(self.kDopplerOutlierMaxVel * self.vel_to_bin / self.kDopplerOutlierShiftStep))
            self.outlier_offsets = torch.arange(-nb_steps, nb_steps + 1, device=self.device).float() * self.kDopplerOutlierShiftStep

            self.gyr_bias = 0.0

            if self.estimate_gyro_bias:
                # Start time (us) of the current stop (None while moving), gyro samples of
                # the stop (times in us, yaw rates), whether the stop gave a bias yet, and the
                # number of its windows rejected as unsteady
                self.stop_start = None
                # Whether the vehicle has moved since the beginning of the sequence
                self.has_moved = False
                self.stop_gyro_t = []
                self.stop_gyro_w = []
                self.stop_bias_set = False
                self.nb_unsteady_windows = 0

    # Weight of the Doppler cost in the joint registration for a predicted speed (m/s):
    # 0 below doppler_fade_min_vel, 1 above doppler_fade_max_vel, linear in between
    def dopplerWeight(self, speed):
        if speed >= self.doppler_fade_max_vel:
            return 1.0
        if speed <= self.doppler_fade_min_vel:
            return 0.0
        return (speed - self.doppler_fade_min_vel) / (self.doppler_fade_max_vel - self.doppler_fade_min_vel)

    # Gyro bias estimation on stops (see the gyro_bias_* options)
    def updateGyroBias(self, velocity_norm, timestamps, imu_data):
        est = self.opts['estimation']
        if self.has_moved:
            moving = velocity_norm >= est['gyro_bias_max_vel']
        else:
            # The first estimate is the least accurate (local map of a single scan): not used
            moving = self.step_counter > 1 and (velocity_norm >= self.kStartStopVelFactor * est['gyro_bias_max_vel']
                                                or np.linalg.norm(self.current_pos) > self.kStartStopMaxDist)
        if moving:
            if (self.stop_bias_set or self.nb_unsteady_windows) and not self.warming_up:
                self.node.get_logger().info(
                    f"Gyro bias {np.degrees(self.gyr_bias):+.4f} deg/s "
                    f"({'updated' if self.stop_bias_set else 'kept'}; {'stop' if self.has_moved else 'initial stop'} of "
                    f"{(self.stop_gyro_t[-1] - self.stop_start) * 1e-6:.1f} s, "
                    f"{self.nb_unsteady_windows} unsteady windows)")
            self.has_moved = True
            self.stop_start = None
            self.stop_gyro_t, self.stop_gyro_w = [], []
            self.stop_bias_set = False
            self.nb_unsteady_windows = 0
            return

        scan_start, scan_end = int(timestamps[0]), int(timestamps[-1])
        if self.stop_start is None:
            self.stop_start = scan_start
        # The IMU samples of consecutive scans can overlap: only the new ones are added
        last_t = self.stop_gyro_t[-1] if self.stop_gyro_t else -np.inf
        for imu in imu_data:
            t = int(imu['timestamp'])
            if self.stop_start <= t <= scan_end and t > last_t:
                self.stop_gyro_t.append(t)
                self.stop_gyro_w.append(float(imu['angular_velocity'][2]))
                last_t = t
        # Only the last gyro_bias_max_stop seconds of the stop are kept
        window_start = max(self.stop_start, scan_end - int(est['gyro_bias_max_stop'] * 1e6))
        first = int(np.searchsorted(self.stop_gyro_t, window_start))
        del self.stop_gyro_t[:first], self.stop_gyro_w[:first]

        # The stop that the sequence starts with: already settled
        start_stop = not self.has_moved
        if (scan_end - self.stop_start) * 1e-6 < est['gyro_bias_min_stop_start' if start_stop else 'gyro_bias_min_stop']:
            return
        lo = window_start + (0 if start_stop else int(est['gyro_bias_trim_start'] * 1e6))
        hi = scan_end - int(est['gyro_bias_trim_end'] * 1e6)
        t = np.asarray(self.stop_gyro_t)
        keep = (t >= lo) & (t <= hi)
        if not np.any(keep):
            return
        t, w = t[keep], np.asarray(self.stop_gyro_w)[keep]
        # Steadiness check: the vehicle must not rotate within the window
        bins = ((t - lo) // int(est['gyro_bias_steady_bin'] * 1e6)).astype(np.int64)
        counts = np.bincount(bins)
        valid = counts >= 5
        if np.count_nonzero(valid) > 1:
            bin_means = np.bincount(bins, weights=w)[valid] / counts[valid]
            if np.max(np.abs(bin_means - np.median(bin_means))) > est['gyro_bias_max_dev']:
                self.nb_unsteady_windows += 1
                return
        if not start_stop and len(t) > 2:
            slope = np.polyfit((t - lo) * 1e-6, w, 1)[0]
            if abs(slope) * (t[-1] - t[0]) * 1e-6 > est['gyro_bias_max_drift']:
                self.nb_unsteady_windows += 1
                return
        self.gyr_bias = float(np.mean(w))
        self.stop_bias_set = True

    def seKernel(self, X1, X2, l_az, l_range):
        temp_X1 = X1.copy()
        temp_X2 = X2.copy()
        temp_X1[:, 0] = temp_X1[:, 0] / l_az
        temp_X2[:, 0] = temp_X2[:, 0] / l_az
        temp_X1[:, 1] = temp_X1[:, 1] / l_range
        temp_X2[:, 1] = temp_X2[:, 1] / l_range
        dist = np.sum((temp_X1[:, np.newaxis, :] - temp_X2[np.newaxis, :, :])**2, axis=2)
        return np.exp(-dist/2)


    # Residuals and Jacobian of the Doppler and direct cost functions. params: lateral velocity bias,
    # scale of the Doppler residuals in the joint cost, chirp sign
    def costFunctionAndJacobian(self, state, params, doppler, direct):
        vy_bias, doppler_scale, sign = params[0], params[1], params[2]
        state_size = state.shape[0]
        shifts, d_shift_d_state, pos, d_pos_d_state, rot, d_rot_d_state = self.dopplerShifts(state, vy_bias, sign, with_jac=True)

        # Doppler cost
        if doppler:
            az_ids = self.doppler_az_ids_sparse
            shift_int = torch.floor(-shifts).long()
            bins = self.doppler_bin_vec_sparse + shift_int[az_ids]
            shift_frac = (-shifts - shift_int)[az_ids]
            aligned_odd_coeff = self.odd_coeff[az_ids, bins]
            interp = shift_frac*aligned_odd_coeff + self.odd_bias[az_ids, bins]
            residual = interp * self.temp_even_img_sparse
            jacobian = ((-aligned_odd_coeff).unsqueeze(-1) * d_shift_d_state[az_ids]) * self.temp_even_img_sparse.unsqueeze(-1)

            # Remove the returns of moving objects (azimuths inconsistent with the ego-motion, static mask)
            residual = residual * self.doppler_az_weight_sparse
            jacobian = jacobian * self.doppler_az_weight_sparse.unsqueeze(-1)

        # Direct cost
        if direct:
            az_ids = self.direct_az_ids_sparse
            # Polar coordinates of the points (range corrected by the Doppler shift, with the sign
            # depending on the chirp of the azimuth), rotated and translated with the pose of their azimuth
            c_az_min = torch.cos(self.azimuths)
            s_az_min = torch.sin(self.azimuths)
            ranges = self.direct_range_sparse + self.direct_range_sign * (shifts[az_ids] * self.shift_to_range)
            x = c_az_min[az_ids] * ranges
            y = s_az_min[az_ids] * ranges
            c_rot_min = torch.cos(rot.reshape(-1))
            s_rot_min = torch.sin(rot.reshape(-1))
            c_rot = c_rot_min[az_ids]
            s_rot = s_rot_min[az_ids]
            x_rot = x * c_rot - y * s_rot
            y_rot = x * s_rot + y * c_rot
            pos = pos.reshape((-1, 2))
            x_trans = x_rot + pos[az_ids, 0]
            y_trans = y_rot + pos[az_ids, 1]

            # Derivative w.r.t. the Doppler shift (- for the even azimuths), rotated
            parity_sign = 1.0 - 2.0 * (torch.arange(c_az_min.shape[0], device=c_az_min.device) % 2 == 0).float()
            d_x_d_shift = c_az_min * parity_sign * self.shift_to_range
            d_y_d_shift = s_az_min * parity_sign * self.shift_to_range
            d_cart_d_shift = torch.stack((c_rot_min * d_x_d_shift - s_rot_min * d_y_d_shift,
                                          s_rot_min * d_x_d_shift + c_rot_min * d_y_d_shift), dim=1)

            # Local map indices: row = x / (-res), col = y / res
            map_idx = torch.stack((x_trans / (-self.local_map_res) + self.local_map_center,
                                   y_trans / self.local_map_res + self.local_map_center), dim=1)
            interp_direct, d_interp_d_row, d_interp_d_col = bilinearInterpolation(self.local_map_blurred, map_idx)
            residual_direct = interp_direct * self.polar_intensity_sparse

            # Derivatives of the cartesian coordinates of each azimuth w.r.t. the state (A, 2, state_size),
            # then of each point (with the rotation term that depends on the point)
            d_cart_az_d_state = d_cart_d_shift.unsqueeze(-1) * d_shift_d_state.unsqueeze(1)
            d_cart_sparse_d_state = d_cart_az_d_state[az_ids]
            if d_rot_d_state is not None:
                d_rot = d_rot_d_state.reshape(-1)[az_ids]
                d_cart_sparse_d_state[:, 0, -1] += -y_rot * d_rot
                d_cart_sparse_d_state[:, 1, -1] += x_rot * d_rot
            d_cart_sparse_d_state = d_cart_sparse_d_state + d_pos_d_state[az_ids].reshape((-1, 2, state_size))

            jacobian_direct = ((d_interp_d_row / (-self.local_map_res)).unsqueeze(-1) * d_cart_sparse_d_state[:, 0, :]
                               + (d_interp_d_col / self.local_map_res).unsqueeze(-1) * d_cart_sparse_d_state[:, 1, :]) * self.polar_intensity_sparse.unsqueeze(-1)

        if doppler and direct:
            # Doppler cost weighted by doppler_weight (fade-out at low speed): the solver
            # maximises the sum of the cubed residuals, hence the cube root
            residual = torch.cat((residual * doppler_scale, residual_direct), 0)
            jacobian = torch.cat((jacobian * doppler_scale, jacobian_direct), 0)
            return residual, jacobian
        elif doppler:
            return residual, jacobian
        return residual_direct, jacobian_direct


    # Direct cost (sum of the cubed residuals) at the given state
    def directCost(self, state, params):
        return torch.sum(self.costFunctionAndJacobian(state, params, False, True)[0]**3)


    # One iteration of the gradient ascent: the state is reverted to the last increasing one (with a
    # halved step) if the cost decreased. Returns the evaluated state, the next one, the cost, the
    # step size, the gradient, and the stop flags (before, after the step). prior: weight of the prior on
    # the position correction (if in the state)
    def solverIteration(self, state, prev_cost, step_quantum, last_state, last_grad, params,
                        doppler, direct, remove_angular, step_tol, cost_tol, prior):
        res, jac = self.costFunctionAndJacobian(state, params, doppler, direct)
        if remove_angular:
            jac = jac[:, :-1]
        grad = 3*torch.sum(res.unsqueeze(-1)**2 * jac, 0)
        cost = torch.sum(res**3)
        if self.position_state:
            cost = cost - prior * torch.sum(state[2:4]**2)
            grad = torch.cat((grad[:2], grad[2:4] - 2.0 * prior * state[2:4], grad[4:]))

        decreased = cost < prev_cost
        state = torch.where(decreased, last_state, state)
        grad = torch.where(decreased, last_grad, grad)
        step_quantum = torch.where(decreased, step_quantum / 2, step_quantum)

        grad_norm = torch.linalg.norm(grad)
        stop_before_step = (step_quantum < 1e-5) | (grad_norm < 1e-9)
        step = (grad / grad_norm) * step_quantum
        if remove_angular:
            step = torch.cat((step, torch.zeros(1, device=step.device)), dim=0)
        step_norm = torch.linalg.norm(step)
        cost_change = cost - prev_cost
        stop_after_step = (step_norm < step_tol) | (torch.abs(cost_change/cost) < cost_tol)
        return state, state + step, cost, step_quantum, grad, torch.stack((stop_before_step, stop_after_step))


    # Gradient ascent solver for the state estimation
    def solve(self, state_init, nb_iter=20, cost_tol=1e-6, step_tol=1e-6, doppler_only=False, params=None):
        with torch.no_grad():
            if params is None:
                params = self.solver_params_doppler_only
            # As there is no local map yet at the first scan, we remove the angular velocity
            # from the state (if any)
            if (not self.use_gyro) and (self.step_counter == 0 or doppler_only):
                remove_angular = True
                doppler_only = True
            else:
                remove_angular = False
            # If there is no local map yet and no Doppler cost, we return the initial state
            # (no registration possible yet)
            if self.step_counter == 0 and not self.use_doppler:
                return state_init
            doppler = self.use_doppler
            direct = (not doppler_only) and (self.step_counter > 0)

            # The gradient ascent keep track of the last increasing state and gradient
            # Thus, if the cost function decreases, we go back to the last increasing
            # state and reduce the step size (no reversion at the first iteration)
            state = state_init.clone()
            prev_cost = -self.inf
            step_quantum = torch.full((), self.kOptFirstStep, device=self.device)
            last_state = state_init.clone()
            last_grad = torch.zeros_like(state[:-1] if remove_angular else state)
            # Weight of the prior on the position correction
            prior = torch.zeros((), device=self.device)
            if self.position_state and direct:
                prior = self.position_prior * self.directCost(state, params)
            for i in range(nb_iter):
                state, next_state, cost, step_quantum, last_grad, stops = self.solverIteration(
                    state, prev_cost, step_quantum, last_state, last_grad, params,
                    doppler, direct, remove_angular, float(step_tol), float(cost_tol), prior)
                last_state = state
                stop_before_step, stop_after_step = stops.tolist()
                if stop_before_step:
                    break
                state = next_state
                if stop_after_step:
                    break
                prev_cost = cost

            return state


    # Fuse the current scan into the local map (at the beginning of the scan), then publish
    # the local map and its pose at the scan timestamp `stamp`
    def updateLocalMap(self, stamp, res):
        with torch.no_grad():
            # Local map pose at the scan timestamp
            rel_pos, rel_rot = self.motion_model.getPosRotSingleHost(self.state_host, stamp)
            stamp_theta = self.localMapTheta(rel_pos, rel_rot)
            c, s = np.cos(self.current_rot), np.sin(self.current_rot)
            xy = self.current_pos + np.array([[c, -s], [s, c]]) @ rel_pos.astype(np.float64)
            xy_theta = np.array([xy[0], xy[1], self.current_rot + float(rel_rot)])

            # Doppler shift correction of each azimuth
            vel_body, scan_pos, scan_rot = self.motion_model.getVelPosRot(self.state_init, with_jac=False)
            shift = (vel_body.reshape((-1, 2))[:, 0:1] * self.vel_to_bin_vec[:, 0:1]
                     + vel_body.reshape((-1, 2))[:, 1:2] * self.vel_to_bin_vec[:, 1:2]).reshape(-1)
            per_line_shift = shift/2.0
            if not self.chirp_up:
                per_line_shift = -per_line_shift
            if self.use_doppler:
                per_line_shift = per_line_shift * (1.0 - 2.0 * (torch.arange(per_line_shift.shape[0], device=self.device) % 2).float())

            # Pose of each azimuth in the frame of the beginning of the scan, inverted
            scan_pos = scan_pos.reshape((-1, 2))
            c_rot = torch.cos(scan_rot)
            s_rot = torch.sin(scan_rot)
            pos_x = -(c_rot * scan_pos[:, 0:1] + s_rot * scan_pos[:, 1:2])
            pos_y = -(-s_rot * scan_pos[:, 0:1] + c_rot * scan_pos[:, 1:2])

            # Undistort the scan to the beginning of the scan, project it in the local map and fuse it
            coords = self.undistortionCoords(self.azimuths, self.undistortion_ranges, pos_x, pos_y,
                                             -scan_rot.reshape((-1, 1)), self.kUndistortionSteps, res)
            polar_target, shifted = self.undistortedPolar(self.polar_intensity[:, :self.max_id], per_line_shift, coords)
            alpha = self.alpha
            if self.alpha_ramp_vel > 0.0:
                speed = float(np.linalg.norm(self.state_host[:2]))
                alpha *= min(speed / self.alpha_ramp_vel, 1.0)
            self.alpha_t.fill_(alpha)
            if self.static_mask and self.use_doppler:
                # The static map is updated in proportion to the motion: at standstill, seeing the same thing again
                # doesn't tell the static objects from the vehicles stopped around
                motion = float(np.linalg.norm(self.state_host[:2])) * (int(self.timestamps[-1]) - int(self.timestamps[0])) * 1e-6
                static_alpha = self.static_alpha * min(1.0, motion / self.kStaticMapMinMotion)
                self.local_map, self.static_map = self.fuseLocalAndStaticMaps(
                    self.local_map, self.static_map, polar_target, self.local_map_polar, self.azimuths, res, self.alpha_t,
                    self.toDevice(np.array(static_alpha, dtype=np.float32)), self.step_counter == 0)
            else:
                self.local_map = self.fuseLocalMap(self.local_map, polar_target, self.local_map_polar, self.azimuths,
                                                   res, self.alpha_t, self.step_counter == 0)

            # Local map at the scan timestamp
            local_map = self.localMapImage(self.local_map, stamp_theta).cpu().numpy()

            # Cumulative returns of the scan (only computed when used)
            cumulative = None
            if self.save_cumulative_image or self.warming_up or self.node.cumulativeReturnsNeeded():
                cumulative = self.cumulativeImage(shifted, coords, self.local_map_polar, self.azimuths, res,
                                                  stamp_theta).cpu().numpy()
            if self.warming_up:
                return
            if cumulative is not None:
                self.node.publishCumulativeReturns(cumulative, stamp)

            self.node.publishLocalMap(local_map, xy_theta, stamp)
            if self.save_local_maps:
                self.node.writeLocalMap(local_map, xy_theta, stamp)
            if self.save_cumulative_image:
                self.node.writeCumulativeImage(cumulative, stamp)


    # Get the Doppler velocity separately from the odometry step for the tuning of lateral velocity bias
    def getDopplerVelocity(self):
        with torch.no_grad():
            if not self.use_doppler:
                raise ValueError("Doppler not used")
            params = self.toDevice(np.array([self.vy_bias, 1.0, 1.0 if self.chirp_up else -1.0], dtype=np.float32))
            result = self.solve(self.state_init, self.opts['solver']['nb_iter'], self.opts['solver']['cost_tol'], self.opts['solver']['step_tol'], doppler_only=True, params=params)
            return result[:2].detach().cpu().numpy()

    # Pull the state estimate
    def getAzPosRot(self):
        with torch.no_grad():
            c, s = np.cos(self.current_rot), np.sin(self.current_rot)
            _, scan_pos, scan_rot = self.motion_model.getVelPosRot(self.state_init, with_jac=False)
            scan_pos = scan_pos.reshape((-1, 2)).double().cpu().numpy()
            pos = np.array([[c, -s], [s, c]]) @ scan_pos.T + self.current_pos.reshape((2, 1))
            rot = scan_rot.double().cpu().numpy() + self.current_rot
            return pos, rot

    def getPose(self, time):
        frame_pos, frame_rot = self.motion_model.getPosRotSingleHost(self.state_host, time)
        frame_pos = frame_pos.astype(np.float64)
        c_rot, s_rot = np.cos(self.current_rot), np.sin(self.current_rot)
        pos = np.array([[c_rot, -s_rot], [s_rot, c_rot]]) @ frame_pos + self.current_pos
        rot = float(frame_rot) + self.current_rot
        pose = np.zeros((4, 4), dtype=np.float64)
        pose[0:2, 0:2] = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
        pose[0:2, 3] = pos
        pose[2, 2] = 1.0
        pose[3, 3] = 1.0
        return pose
