// Per-frame direct radar localization against a voxel map
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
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
    double scan = 0.0;    // building the LocalMapScan (reference implementation only)
    double voxels = 0.0;  // map voxels within range
    double solve = 0.0;   // Gauss-Newton iterations
    double total = 0.0;
};

struct SpeedOptions {
    // Band-parallel blur, sorted voxel index and inlined interpolation; same result as the reference path up to
    // float rounding
    bool fast = true;
    // Normalize the blurred image over the whole image rather than over the window the solve can reach (which
    // blurs about 30% fewer pixels, with slightly different intensities)
    bool blur_full_norm = true;

    static SpeedOptions load(const YAML::Node& node) {
        SpeedOptions o;
        if (!node) return o;
        o.fast = node["fast"].as<bool>(o.fast);
        o.blur_full_norm = node["blur_full_norm"].as<bool>(o.blur_full_norm);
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
        if (speed_.fast) {
            build_voxel_index();
        }
    }

    // Aligns a raw 8-bit DRO local map (and optional cumulative returns) to the map, starting from init_pose.
    // blur_scale widens the Gaussian blur.
    Result localize(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                    const lgmath::se2::Transformation& init_pose, int64_t t_us, int frame_idx,
                    double blur_scale = 1.0) const {
        return speed_.fast ? localize_fast(img_u8, cumul_u8, res, init_pose, blur_scale)
                           : localize_reference(img_u8, cumul_u8, res, init_pose, t_us, frame_idx, blur_scale);
    }

private:
    using Clock = std::chrono::steady_clock;

    static double ms(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    ba::FrameProcessingOptions blur_options(double blur_scale) const {
        ba::FrameProcessingOptions proc = proc_;
        if (blur_scale != 1.0) {
            proc.adaptive_blur = false;
            proc.gauss_blur_sigma *= blur_scale;
        }
        return proc;
    }

    Result localize_reference(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                              const lgmath::se2::Transformation& init_pose, int64_t t_us, int frame_idx,
                              double blur_scale) const {
        Result out;
        const auto t0 = Clock::now();
        const cv::Mat local_map = ba::LocalMapScan::blur(img_u8, blur_options(blur_scale));
        const auto t1 = Clock::now();

        ba::LocalMapScan scan(t_us, frame_idx, res, proc_.max_dist, opt_, init_pose.toSE3(), local_map, cumul_u8);
        const auto t2 = Clock::now();

        // Voxels are fetched once: the pose moves little during the solve
        const auto voxel_keys = map_.get_voxels_in_range(init_pose, proc_.max_dist);
        const auto t3 = Clock::now();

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
        const auto t4 = Clock::now();

        out.pose = scan.pose2d();
        out.times.blur = ms(t0, t1);
        out.times.scan = ms(t1, t2);
        out.times.voxels = ms(t2, t3);
        out.times.solve = ms(t3, t4);
        out.times.total = ms(t0, t4);
        return out;
    }

    Result localize_fast(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                         const lgmath::se2::Transformation& init_pose, double blur_scale) const {
        Result out;
        const auto t0 = Clock::now();

        // Only the window that measurements within max_dist can reach is used
        const int cx = crop_margin(img_u8.cols, res);
        const int cy = crop_margin(img_u8.rows, res);
        const cv::Rect win(cx, cy, img_u8.cols - 2 * cx, img_u8.rows - 2 * cy);
        cv::Mat local_map;
        if (proc_.adaptive_blur && blur_scale == 1.0) {
            local_map = ba::LocalMapScan::blur(img_u8, proc_)(win);
        } else {
            const cv::Rect region = speed_.blur_full_norm ? cv::Rect(0, 0, img_u8.cols, img_u8.rows) : win;
            local_map = blur_bands(img_u8, region, win, proc_.gauss_blur_sigma * blur_scale);
        }
        const cv::Mat cumul = cumul_u8.empty() ? cv::Mat() : cumul_u8(win);
        const auto t1 = Clock::now();

        // Voxels are fetched once: the pose moves little during the solve
        std::vector<double> vx, vy, vi;
        voxels_in_range(init_pose, vx, vy, vi);
        const size_t n = vx.size();
        const auto t2 = Clock::now();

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
#pragma omp parallel for num_threads(num_threads_) schedule(static) \
    reduction(+ : h00, h01, h02, h11, h12, h22, g0, g1, g2, cost, count)
            for (size_t i = 0; i < n; ++i) {
                // Voxel in the scan frame, then in pixels (u right, v down, origin at the top-left corner)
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
        const auto t3 = Clock::now();

        out.pose = pose.toSE2();
        out.times.blur = ms(t0, t1);
        out.times.voxels = ms(t1, t2);
        out.times.solve = ms(t2, t3);
        out.times.total = ms(t0, t3);
        return out;
    }

    // Pixels dropped on each side of a dimension
    int crop_margin(int size, double res) const {
        const double half = std::ceil(proc_.max_dist / res) + 2.0;
        const double margin = std::floor(0.5 * (size - 1) - half);
        return (std::isfinite(margin) && margin > 0.0) ? static_cast<int>(margin) : 0;
    }

    // Gaussian blur of region in row bands blurred in parallel, each with kernel-radius halo rows so the result
    // equals a whole-image blur; normalized to [0, 1] over region, with the window (inside region) returned in
    // 8 bits
    cv::Mat blur_bands(const cv::Mat& img_u8, const cv::Rect& region, const cv::Rect& win, double sigma) const {
        const int ksize = (static_cast<int>(std::ceil(6 * sigma)) | 1);
        const int r = ksize / 2;
        const int nbands = std::max(1, std::min(region.height, 2 * num_threads_));
        // Region plus the halo of columns the horizontal pass reads, within the image
        const int x0 = std::max(0, region.x - r);
        const int x1 = std::min(img_u8.cols, region.x + region.width + r);
        blurred_.create(region.height, region.width, CV_32F);
        std::vector<float> lo(nbands), hi(nbands);
#pragma omp parallel for num_threads(num_threads_) schedule(dynamic, 1)
        for (int b = 0; b < nbands; ++b) {
            const int ya = region.y + region.height * b / nbands;
            const int yb = region.y + region.height * (b + 1) / nbands;
            const int h0 = std::max(0, ya - r);
            const int h1 = std::min(img_u8.rows, yb + r);
            cv::Mat src, dst;
            img_u8(cv::Range(h0, h1), cv::Range(x0, x1)).convertTo(src, CV_32F, 1.0 / 255.0);
            // Rows and columns past the halo are past the image edge, which OpenCV reflects as for the whole image
            cv::GaussianBlur(src, dst, cv::Size(ksize, ksize), sigma);
            const cv::Mat inner =
                dst(cv::Range(ya - h0, yb - h0), cv::Range(region.x - x0, region.x - x0 + region.width));
            inner.copyTo(blurred_.rowRange(ya - region.y, yb - region.y));
            double mn, mx;
            cv::minMaxIdx(inner, &mn, &mx);
            lo[b] = static_cast<float>(mn);
            hi[b] = static_cast<float>(mx);
        }
        const float min_val = *std::min_element(lo.begin(), lo.end());
        const float max_val = *std::max_element(hi.begin(), hi.end());

        // (v - min) / (max - min), clamped to [0, 1], to 8 bits
        cv::Mat out(win.height, win.width, CV_8U);
        const float scale = max_val > min_val ? 255.0f / (max_val - min_val) : 0.0f;
        const float shift = -min_val * scale;
#pragma omp parallel for num_threads(num_threads_) schedule(static)
        for (int y = 0; y < win.height; ++y) {
            const float* o = blurred_.ptr<float>(win.y - region.y + y) + (win.x - region.x);
            uint8_t* d = out.ptr<uint8_t>(y);
            for (int x = 0; x < win.width; ++x) d[x] = cv::saturate_cast<uint8_t>(o[x] * scale + shift);
        }
        return out;
    }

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

    // Voxels within max_dist of the pose, in (x, y) order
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

    // 8-bit to [0, 1], computed by OpenCV so values match its float conversion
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
    mutable cv::Mat blurred_;        // blur buffer, kept between frames
};

}  // namespace drl
