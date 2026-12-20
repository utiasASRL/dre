// Per-frame direct radar localization against a voxel map, shared by loc_node and drl_bench
#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include <ba/map/voxel_map.hpp>
#include <ba/scans/local_map_scan.hpp>
#include <ba/utils/ba_config.hpp>
#include <lgmath/se2/Transformation.hpp>

namespace drl {

// Wall time of each stage of one frame, in ms
struct StageTimes {
    double blur = 0.0;
    double scan = 0.0;    // building the scan from the blurred image
    double voxels = 0.0;  // map voxels within range
    double solve = 0.0;   // Gauss-Newton iterations
    double total = 0.0;
};

// Implementation choices that trade nothing or little accuracy for speed (defaults = reference implementation)
struct SpeedOptions {
    bool fast_solve = false;     // flat voxel arrays and an inlined interpolation with the pose inverse hoisted
    std::string blur = "reference";  // reference (LocalMapScan::blur), cv32 / cv16 (OpenCV float / fixed point on
                                     // the crop window), sep (multithreaded separable float blur)
    bool blur_full_norm = true;  // sep: normalize over the whole image as the reference does, else over the window
    int solve_threads = 0;       // threads for the solve (<=0: num_threads)
    int blur_threads = 0;        // threads for the sep blur (<=0: num_threads)

    bool any() const { return fast_solve || blur != "reference"; }

    static SpeedOptions load(const YAML::Node& node) {
        SpeedOptions o;
        if (!node) return o;
        o.fast_solve = node["fast_solve"].as<bool>(o.fast_solve);
        o.blur = node["blur"].as<std::string>(o.blur);
        o.blur_full_norm = node["blur_full_norm"].as<bool>(o.blur_full_norm);
        o.solve_threads = node["solve_threads"].as<int>(o.solve_threads);
        o.blur_threads = node["blur_threads"].as<int>(o.blur_threads);
        if (o.blur != "reference" && o.blur != "cv32" && o.blur != "cv16" && o.blur != "sep" && o.blur != "bands") {
            throw std::invalid_argument("speed.blur must be reference, cv32, cv16, sep or bands");
        }
        return o;
    }
};

struct Result {
    lgmath::se2::Transformation pose;
    int iterations = 0;
    double cost = 0.0;
    int num_voxels = 0;
    Eigen::Matrix3d lhs = Eigen::Matrix3d::Zero();
    StageTimes times;
};

class Localizer {
public:
    Localizer(const ba::VoxelMap& map, const ba::FrameProcessingOptions& proc, const ba::OptimizationOptions& opt,
              int num_threads, const SpeedOptions& speed = SpeedOptions())
        : map_(map), proc_(proc), opt_(opt), num_threads_(num_threads), speed_(speed) {
        if (speed_.fast_solve) {
            build_voxel_index();
        }
    }

    // Aligns a raw 8-bit DRO local map (and optional cumulative returns) to the map, starting from init_pose.
    // blur_scale widens the Gaussian blur.
    Result localize(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                    const lgmath::se2::Transformation& init_pose, int64_t t_us, int frame_idx,
                    double blur_scale = 1.0) const {
        if (speed_.any()) {
            return localize_fast(img_u8, cumul_u8, res, init_pose, blur_scale);
        }
        using clock = std::chrono::steady_clock;
        const auto ms = [](clock::time_point a, clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        Result out;
        const auto t0 = clock::now();

        ba::FrameProcessingOptions proc = proc_;
        if (blur_scale != 1.0) {
            proc.adaptive_blur = false;
            proc.gauss_blur_sigma *= blur_scale;
        }
        const cv::Mat local_map = ba::LocalMapScan::blur(img_u8, proc);
        const auto t1 = clock::now();

        ba::LocalMapScan scan(t_us, frame_idx, res, proc_.max_dist, opt_, init_pose.toSE3(), local_map, cumul_u8);
        const auto t2 = clock::now();

        // Voxels are fetched once: the pose moves little during the solve
        const auto voxel_keys = map_.get_voxels_in_range(init_pose, proc_.max_dist);
        const auto t3 = clock::now();

        Eigen::Matrix3d& lhs = out.lhs;
        double prev_cost = 0.0;
        for (int iter = 0; iter < opt_.max_iterations; ++iter) {
            Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
            lhs.setZero();
            double cost = 0.0;
            int num_voxels = 0;

#pragma omp parallel num_threads(num_threads_)
            {
                Eigen::Matrix3d lhs_local = Eigen::Matrix3d::Zero();
                Eigen::Vector3d rhs_local = Eigen::Vector3d::Zero();
                double cost_local = 0.0;
                int count_local = 0;

#pragma omp for schedule(static)
                for (size_t i = 0; i < voxel_keys.size(); ++i) {
                    const auto& idx = voxel_keys[i];
                    const double vx = static_cast<double>(idx.first) * map_.res();
                    const double vy = static_cast<double>(idx.second) * map_.res();
                    const auto meas = scan.interpolate(vx, vy);
                    if (!meas.has_value()) {
                        continue;
                    }
                    const double w_sqrt = std::sqrt(1.0 / meas->covariance);
                    const double err = (map_.at(idx) - meas->intensity) * w_sqrt;
                    const Eigen::Matrix<double, 1, 3> jac = -meas->jacobian * w_sqrt;
                    lhs_local += jac.transpose() * jac;
                    rhs_local += jac.transpose() * err;
                    cost_local += 0.5 * err * err;
                    ++count_local;
                }

#pragma omp critical
                {
                    lhs += lhs_local;
                    rhs += rhs_local;
                    cost += cost_local;
                    num_voxels += count_local;
                }
            }
            out.cost = cost;
            out.num_voxels = num_voxels;

            if (num_voxels == 0) {
                break;
            }
            Eigen::LDLT<Eigen::Matrix3d> ldlt(lhs);
            if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
                break;
            }
            const Eigen::Vector3d delta = -opt_.alpha * ldlt.solve(rhs);
            scan.update_pose(delta);
            out.iterations = iter + 1;

            if (iter != 0 &&
                (delta.norm() < opt_.convergence_tol || std::abs(prev_cost - cost) < opt_.convergence_tol)) {
                break;
            }
            prev_cost = cost;
        }
        const auto t4 = clock::now();

        out.pose = scan.pose2d();
        out.times.blur = ms(t0, t1);
        out.times.scan = ms(t1, t2);
        out.times.voxels = ms(t2, t3);
        out.times.solve = ms(t3, t4);
        out.times.total = ms(t0, t4);
        return out;
    }

private:
    // Map voxels sorted by (x, y) index, with the start of each x column, for range queries without hashing
    void build_voxel_index() {
        const auto keys = map_.get_sorted_keys();
        vox_y_.resize(keys.size());
        vox_val_.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i == 0 || keys[i].first != keys[i - 1].first) {
                col_x_.push_back(keys[i].first);
                col_start_.push_back(i);
            }
            vox_y_[i] = keys[i].second;
            vox_val_[i] = map_.at(keys[i]);
        }
        col_start_.push_back(keys.size());
    }

    // Same voxels, in the same order, as VoxelMap::get_voxels_in_range
    void voxels_in_range(const lgmath::se2::Transformation& pose, std::vector<double>& vx, std::vector<double>& vy,
                         std::vector<double>& vi) const {
        const double res = map_.res();
        const double max_dist = proc_.max_dist;
        const Eigen::Matrix3d pose_mat = pose.matrix();
        const auto center = map_.index(pose_mat(0, 2), pose_mat(1, 2));
        const int32_t n = static_cast<int32_t>(std::ceil(max_dist / res));
        const auto inside = [&](int32_t da, int32_t db) {
            return !(std::sqrt(std::pow(da * res, 2) + std::pow(db * res, 2)) > max_dist);
        };
        auto col = std::lower_bound(col_x_.begin(), col_x_.end(), center.first - n);
        for (; col != col_x_.end() && *col <= center.first + n; ++col) {
            const int32_t da = *col - center.first;
            // Largest |db| <= n inside the circle
            const double rem = max_dist * max_dist - (da * res) * (da * res);
            int32_t h = rem >= 0.0 ? std::min<int32_t>(n, static_cast<int32_t>(std::floor(std::sqrt(rem) / res))) : -1;
            while (h + 1 <= n && inside(da, h + 1)) ++h;
            while (h >= 0 && !inside(da, h)) --h;
            if (h < 0) continue;
            const size_t c = static_cast<size_t>(col - col_x_.begin());
            const auto first = vox_y_.begin() + col_start_[c];
            const auto last = vox_y_.begin() + col_start_[c + 1];
            const auto lo = std::lower_bound(first, last, center.second - h);
            const auto hi = std::upper_bound(lo, last, center.second + h);
            for (auto it = lo; it != hi; ++it) {
                vx.push_back(static_cast<double>(*col) * res);
                vy.push_back(static_cast<double>(*it) * res);
                vi.push_back(vox_val_[static_cast<size_t>(it - vox_y_.begin())]);
            }
        }
    }

    // Pixels dropped on each side of a dimension, as LocalMapScan crops
    int crop_margin(int size, double res) const {
        const double half = std::ceil(proc_.max_dist / res) + 2.0;
        const double margin = std::floor(0.5 * (size - 1) - half);
        return (std::isfinite(margin) && margin > 0.0) ? static_cast<int>(margin) : 0;
    }

    // Blurred, [0, 1]-normalized 8-bit image of the crop window only, with OpenCV. Pixels within the kernel
    // radius outside the window are still read, so values match a full-image blur; the normalization range
    // is taken over the window.
    cv::Mat blur_window_cv(const cv::Mat& img_u8, const cv::Rect& win, double sigma) const {
        const int ksize = (static_cast<int>(std::ceil(6 * sigma)) | 1);
        const int r = ksize / 2;
        const cv::Rect padded = (cv::Rect(win.x - r, win.y - r, win.width + 2 * r, win.height + 2 * r)) &
                                cv::Rect(0, 0, img_u8.cols, img_u8.rows);
        const cv::Rect inner(win.x - padded.x, win.y - padded.y, win.width, win.height);
        cv::Mat src, blurred;
        if (speed_.blur == "cv16") {
            img_u8(padded).convertTo(src, CV_16U, 256.0);
        } else {
            img_u8(padded).convertTo(src, CV_32F, 1.0 / 255.0);
        }
        cv::GaussianBlur(src, blurred, cv::Size(ksize, ksize), sigma);
        const cv::Mat b = blurred(inner);
        double min_val, max_val;
        cv::minMaxLoc(b, &min_val, &max_val);
        cv::Mat out;
        const double scale = max_val > min_val ? 255.0 / (max_val - min_val) : 0.0;
        b.convertTo(out, CV_8U, scale, -min_val * scale);
        return out;
    }

    // LocalMapScan::blur split into row bands blurred in parallel by OpenCV (its float GaussianBlur is single
    // threaded). Each band is converted with kernel-radius halo rows, so it matches a whole-image blur; the
    // [0, 1] normalization is over region and only the window (inside region) is quantized to 8 bits.
    cv::Mat blur_bands(const cv::Mat& img_u8, const cv::Rect& region, const cv::Rect& win, double sigma) const {
        const int ksize = (static_cast<int>(std::ceil(6 * sigma)) | 1);
        const int r = ksize / 2;
        const int threads = speed_.blur_threads > 0 ? speed_.blur_threads : num_threads_;
        const int nbands = std::max(1, std::min(region.height, 2 * threads));
        // Region plus the halo of columns the horizontal pass reads, within the image
        const int x0 = std::max(0, region.x - r);
        const int x1 = std::min(img_u8.cols, region.x + region.width + r);
        blurred_.create(region.height, region.width, CV_32F);
        std::vector<float> lo(nbands), hi(nbands);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int b = 0; b < nbands; ++b) {
            const int ya = region.y + region.height * b / nbands;
            const int yb = region.y + region.height * (b + 1) / nbands;
            const int h0 = std::max(0, ya - r);
            const int h1 = std::min(img_u8.rows, yb + r);
            cv::Mat src, dst;
            img_u8(cv::Range(h0, h1), cv::Range(x0, x1)).convertTo(src, CV_32F, 1.0 / 255.0);
            // Rows and columns beyond the halo are those past the image edge, where OpenCV reflects as for
            // the whole image
            cv::GaussianBlur(src, dst, cv::Size(ksize, ksize), sigma);
            const cv::Mat inner = dst(cv::Range(ya - h0, yb - h0), cv::Range(region.x - x0, region.x - x0 + region.width));
            inner.copyTo(blurred_.rowRange(ya - region.y, yb - region.y));
            double mn, mx;
            cv::minMaxIdx(inner, &mn, &mx);
            lo[b] = static_cast<float>(mn);
            hi[b] = static_cast<float>(mx);
        }
        const float min_val = *std::min_element(lo.begin(), lo.end());
        const float max_val = *std::max_element(hi.begin(), hi.end());

        cv::Mat out(win.height, win.width, CV_8U);
        const float scale = max_val > min_val ? 255.0f / (max_val - min_val) : 0.0f;
        const float shift = -min_val * scale;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < win.height; ++y) {
            const float* o = blurred_.ptr<float>(win.y - region.y + y) + (win.x - region.x);
            uint8_t* d = out.ptr<uint8_t>(y);
            for (int x = 0; x < win.width; ++x) d[x] = cv::saturate_cast<uint8_t>(o[x] * scale + shift);
        }
        return out;
    }

    // Index into [0, n) with OpenCV's default border (BORDER_REFLECT_101)
    static int reflect101(int i, int n) {
        if (n == 1) return 0;
        while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
        return i;
    }

    // Separable float Gaussian blur over region, parallel over rows, then [0, 1] normalization over region and
    // quantization of the window (inside region) to 8 bits. Matches LocalMapScan::blur when region is the image.
    cv::Mat blur_sep(const cv::Mat& img_u8, const cv::Rect& region, const cv::Rect& win, double sigma) const {
        const int ksize = (static_cast<int>(std::ceil(6 * sigma)) | 1);
        const int r = ksize / 2;
        if (ksize > 128) {
            return blur_window_cv(img_u8, win, sigma);  // wider than the row tables below
        }
        const cv::Mat kmat = cv::getGaussianKernel(ksize, sigma, CV_32F);
        const float* k = kmat.ptr<float>();
        const int W = img_u8.cols;
        const int H = img_u8.rows;
        const int threads = speed_.blur_threads > 0 ? speed_.blur_threads : num_threads_;
        const float u8_scale = static_cast<float>(1.0 / 255.0);  // as cv::Mat::convertTo scales

        // Horizontal pass over every source row the vertical pass reads
        const int y0 = std::max(0, region.y - r);
        const int y1 = std::min(H, region.y + region.height + r);
        const int rw = region.width;
        tmp_.create(y1 - y0, rw, CV_32F);
        row_nonzero_.assign(y1 - y0, 0);
#pragma omp parallel num_threads(threads)
        {
            std::vector<float> buf(rw + 2 * r);
#pragma omp for schedule(static)
            for (int y = y0; y < y1; ++y) {
                const uint8_t* src = img_u8.ptr<uint8_t>(y);
                float* __restrict t = tmp_.ptr<float>(y - y0);
                const int i0 = region.x - r;
                bool any = false;
                if (i0 >= 0 && i0 + rw + 2 * r <= W) {
                    const uint8_t* __restrict s = src + i0;
                    float* __restrict bp = buf.data();
                    unsigned acc = 0;
                    for (int c = 0; c < rw + 2 * r; ++c) acc |= s[c];
                    any = acc != 0;
                    if (any) {
                        for (int c = 0; c < rw + 2 * r; ++c) bp[c] = static_cast<float>(s[c]) * u8_scale;
                    }
                } else {
                    for (int c = 0; c < rw + 2 * r; ++c) {
                        const int i = i0 + c;
                        const uint8_t v = src[(i >= 0 && i < W) ? i : reflect101(i, W)];
                        any |= v != 0;
                        buf[c] = static_cast<float>(v) * u8_scale;
                    }
                }
                row_nonzero_[y - y0] = any;
                if (!any) {
                    std::fill(t, t + rw, 0.0f);
                    continue;
                }
                // Symmetric kernel: mirrored taps are added before weighting
                const float* __restrict b = buf.data();
                for (int x = 0; x < rw; ++x) t[x] = k[r] * b[x + r];
                for (int j = 0; j < r; ++j) {
                    const float kj = k[j];
                    const float* __restrict bl = b + j;
                    const float* __restrict br = b + 2 * r - j;
                    for (int x = 0; x < rw; ++x) t[x] += kj * (bl[x] + br[x]);
                }
            }
        }

        // Vertical pass, kRows output rows per sweep over their input rows so each input row is read once per
        // sweep, in strips that keep the accumulators in L1; tracks the range of the result
        constexpr int kRows = 4;
        constexpr int kStrip = 512;
        blurred_.create(region.height, rw, CV_32F);
        float min_val = std::numeric_limits<float>::max();
        float max_val = std::numeric_limits<float>::lowest();
        const int nblocks = (region.height + kRows - 1) / kRows;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(min : min_val) reduction(max : max_val)
        for (int blk = 0; blk < nblocks; ++blk) {
            const int ya = blk * kRows;
            const int nr = std::min(kRows, region.height - ya);
            // Input row i of the sweep feeds output row m with weight k[i - m]
            const int nin = nr + ksize - 1;
            const float* in_rows[kRows + 128];
            bool in_nz[kRows + 128];
            for (int i = 0; i < nin; ++i) {
                const int ri = reflect101(region.y + ya + i - r, H) - y0;
                in_rows[i] = tmp_.ptr<float>(ri);
                in_nz[i] = row_nonzero_[ri];
            }
            for (int x0 = 0; x0 < rw; x0 += kStrip) {
                const int len = std::min(kStrip, rw - x0);
                float acc[kRows][kStrip];
                for (int m = 0; m < nr; ++m) std::fill(acc[m], acc[m] + len, 0.0f);
                for (int i = 0; i < nin; ++i) {
                    if (!in_nz[i]) continue;
                    const float* __restrict t = in_rows[i] + x0;
                    for (int m = 0; m < nr; ++m) {
                        const int j = i - m;
                        if (j < 0 || j >= ksize) continue;
                        const float kj = k[j];
                        float* __restrict am = acc[m];
                        for (int x = 0; x < len; ++x) am[x] += kj * t[x];
                    }
                }
                for (int m = 0; m < nr; ++m) {
                    std::copy(acc[m], acc[m] + len, blurred_.ptr<float>(ya + m) + x0);
                }
            }
            double blo, bhi;
            cv::minMaxIdx(blurred_.rowRange(ya, ya + nr), &blo, &bhi);
            const float lo = static_cast<float>(blo);
            const float hi = static_cast<float>(bhi);
            min_val = std::min(min_val, lo);
            max_val = std::max(max_val, hi);
        }

        // (v - min) / (max - min) clamped to [0, 1], to 8 bits
        cv::Mat out(win.height, win.width, CV_8U);
        const float scale = max_val > min_val ? 255.0f / (max_val - min_val) : 0.0f;
        const float shift = -min_val * scale;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < win.height; ++y) {
            const float* o = blurred_.ptr<float>(win.y - region.y + y) + (win.x - region.x);
            uint8_t* d = out.ptr<uint8_t>(y);
            for (int x = 0; x < win.width; ++x) d[x] = cv::saturate_cast<uint8_t>(o[x] * scale + shift);
        }
        return out;
    }

    Result localize_fast(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                         const lgmath::se2::Transformation& init_pose, double blur_scale) const {
        using clock = std::chrono::steady_clock;
        const auto ms = [](clock::time_point a, clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        Result out;
        const auto t0 = clock::now();

        const int cx = crop_margin(img_u8.cols, res);
        const int cy = crop_margin(img_u8.rows, res);
        const cv::Rect win(cx, cy, img_u8.cols - 2 * cx, img_u8.rows - 2 * cy);
        cv::Mat local_map;
        const double sigma = proc_.gauss_blur_sigma * blur_scale;
        if (speed_.blur == "reference" || (proc_.adaptive_blur && blur_scale == 1.0)) {
            ba::FrameProcessingOptions proc = proc_;
            if (blur_scale != 1.0) {
                proc.adaptive_blur = false;
                proc.gauss_blur_sigma *= blur_scale;
            }
            local_map = ba::LocalMapScan::blur(img_u8, proc)(win);
        } else if (speed_.blur == "sep" || speed_.blur == "bands") {
            const cv::Rect region = speed_.blur_full_norm ? cv::Rect(0, 0, img_u8.cols, img_u8.rows) : win;
            local_map = speed_.blur == "sep" ? blur_sep(img_u8, region, win, sigma)
                                             : blur_bands(img_u8, region, win, sigma);
        } else {
            local_map = blur_window_cv(img_u8, win, sigma);
        }
        const cv::Mat cumul = cumul_u8.empty() ? cv::Mat() : cumul_u8(win);
        const auto t1 = clock::now();

        // Map voxels within range, as flat arrays
        std::vector<double> vx, vy, vi;
        voxels_in_range(init_pose, vx, vy, vi);
        const size_t n = vx.size();
        const auto t3 = clock::now();

        const auto& lut = u8_lut();
        const int W = local_map.cols;
        const int H = local_map.rows;
        const double inv_res = 1.0 / res;
        const double cu = 0.5 * (W - 1);
        const double cv_ = 0.5 * (H - 1);
        const double max_r2 = proc_.max_dist * proc_.max_dist;
        const double meas_var = opt_.meas_std * opt_.meas_std;
        const double range_var = opt_.range_factor * opt_.range_factor;
        const bool use_cumul = !cumul.empty();
        const double cumul_thresh = opt_.cumul_thresh;
        const double zero_thresh = opt_.zero_thresh;
        const int threads = speed_.solve_threads > 0 ? speed_.solve_threads : num_threads_;

        lgmath::se3::Transformation pose = init_pose.toSE3();
        Eigen::Matrix3d& lhs = out.lhs;
        double prev_cost = 0.0;
        for (int iter = 0; iter < opt_.max_iterations; ++iter) {
            const Eigen::Matrix3d Tinv = pose.toSE2().inverse().matrix();
            const double a00 = Tinv(0, 0), a01 = Tinv(0, 1), a10 = Tinv(1, 0), a11 = Tinv(1, 1);
            const double b0 = Tinv(0, 2), b1 = Tinv(1, 2);

            // Upper triangle of lhs, rhs, cost, count
            double h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0, g0 = 0, g1 = 0, g2 = 0, cost = 0;
            int count = 0;
#pragma omp parallel for num_threads(threads) schedule(static) \
    reduction(+ : h00, h01, h02, h11, h12, h22, g0, g1, g2, cost, count)
            for (size_t i = 0; i < n; ++i) {
                const double px = a00 * vx[i] + a01 * vy[i] + b0;
                const double py = a10 * vx[i] + a11 * vy[i] + b1;
                const double range2 = px * px + py * py;
                if (range2 > max_r2) continue;
                const double u = py * inv_res + cu;
                const double v = -px * inv_res + cv_;
                const double uf = std::floor(u);
                const double vf = std::floor(v);
                const int a = static_cast<int>(uf);
                const int b = static_cast<int>(vf);
                if (a < 0 || b < 0 || a >= W - 1 || b >= H - 1) continue;
                const uint8_t* row0 = local_map.ptr<uint8_t>(b);
                const uint8_t* row1 = local_map.ptr<uint8_t>(b + 1);
                const double i_ab = lut[row0[a]];
                if (use_cumul) {
                    const double c = lut[cumul.ptr<uint8_t>(b)[a]];
                    if (c > cumul_thresh) continue;
                    if (i_ab < 0.1 && c > zero_thresh) continue;
                }
                const double i_ab1 = lut[row1[a]];
                const double i_a1b = lut[row0[a + 1]];
                const double i_a1b1 = lut[row1[a + 1]];
                const double ut = u - uf;
                const double vt = v - vf;
                const double w0 = (1.0 - ut) * (1.0 - vt);
                const double w1 = (1.0 - ut) * vt;
                const double w2 = ut * (1.0 - vt);
                const double w3 = ut * vt;
                const double inten = w0 * i_ab + w1 * i_ab1 + w2 * i_a1b + w3 * i_a1b1;
                const double dbdu = (1.0 - vt) * (i_a1b - i_ab) + vt * (i_a1b1 - i_ab1);
                const double dbdv = (1.0 - ut) * (i_ab1 - i_ab) + ut * (i_a1b1 - i_a1b);
                const double cov = (w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3) * meas_var + range_var * range2;
                const double w_sqrt = std::sqrt(1.0 / cov);
                // Jacobian of the measured intensity w.r.t. the SE(2) pose, negated and weighted
                const double j0 = dbdv * inv_res * w_sqrt;
                const double j1 = -dbdu * inv_res * w_sqrt;
                const double j2 = -(dbdu * px + dbdv * py) * inv_res * w_sqrt;
                const double err = (vi[i] - inten) * w_sqrt;
                h00 += j0 * j0; h01 += j0 * j1; h02 += j0 * j2;
                h11 += j1 * j1; h12 += j1 * j2; h22 += j2 * j2;
                g0 += j0 * err; g1 += j1 * err; g2 += j2 * err;
                cost += 0.5 * err * err;
                ++count;
            }
            lhs << h00, h01, h02, h01, h11, h12, h02, h12, h22;
            const Eigen::Vector3d rhs(g0, g1, g2);
            out.cost = cost;
            out.num_voxels = count;

            if (count == 0) {
                break;
            }
            Eigen::LDLT<Eigen::Matrix3d> ldlt(lhs);
            if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
                break;
            }
            const Eigen::Vector3d delta = -opt_.alpha * ldlt.solve(rhs);
            Eigen::Matrix<double, 6, 1> xi;
            xi << delta(0), delta(1), 0.0, 0.0, 0.0, delta(2);
            pose = pose * lgmath::se3::Transformation((-xi).eval());
            out.iterations = iter + 1;

            if (iter != 0 &&
                (delta.norm() < opt_.convergence_tol || std::abs(prev_cost - cost) < opt_.convergence_tol)) {
                break;
            }
            prev_cost = cost;
        }
        const auto t4 = clock::now();

        out.pose = pose.toSE2();
        out.times.blur = ms(t0, t1);
        out.times.voxels = ms(t1, t3);
        out.times.solve = ms(t3, t4);
        out.times.total = ms(t0, t4);
        return out;
    }

    static const std::array<float, 256>& u8_lut_f() {
        static const std::array<float, 256> lut = [] {
            std::array<float, 256> v;
            for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(u8_lut()[i]);
            return v;
        }();
        return lut;
    }

    // 8-bit to [0, 1], as LocalMapScan converts
    static const std::array<double, 256>& u8_lut() {
        static const std::array<double, 256> lut = [] {
            cv::Mat in(1, 256, CV_8U);
            for (int i = 0; i < 256; ++i) in.at<uint8_t>(0, i) = static_cast<uint8_t>(i);
            cv::Mat f;
            in.convertTo(f, CV_32F, 1.0 / 255.0);
            std::array<double, 256> v;
            for (int i = 0; i < 256; ++i) v[i] = static_cast<double>(f.at<float>(0, i));
            return v;
        }();
        return lut;
    }

    const ba::VoxelMap& map_;
    ba::FrameProcessingOptions proc_;
    ba::OptimizationOptions opt_;
    int num_threads_;
    SpeedOptions speed_;
    std::vector<int32_t> col_x_;     // voxel index: distinct x, ascending
    std::vector<size_t> col_start_;  // first voxel of each column, plus the end
    std::vector<int32_t> vox_y_;     // y of every voxel, sorted within its column
    std::vector<double> vox_val_;
    mutable cv::Mat tmp_;     // sep blur buffers, kept between frames
    mutable cv::Mat blurred_;
    mutable std::vector<uint8_t> row_nonzero_;
};

}  // namespace drl
