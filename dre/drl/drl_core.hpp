// Per-frame direct radar localization against a voxel map, shared by loc_node and drl_bench
#pragma once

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
    double scan = 0.0;    // building the scan from the blurred image
    double voxels = 0.0;  // map voxels within range
    double solve = 0.0;   // Gauss-Newton iterations
    double total = 0.0;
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
              int num_threads)
        : map_(map), proc_(proc), opt_(opt), num_threads_(num_threads) {}

    // Aligns a raw 8-bit DRO local map (and optional cumulative returns) to the map, starting from init_pose.
    // blur_scale widens the Gaussian blur.
    Result localize(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                    const lgmath::se2::Transformation& init_pose, int64_t t_us, int frame_idx,
                    double blur_scale = 1.0) const {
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
    const ba::VoxelMap& map_;
    ba::FrameProcessingOptions proc_;
    ba::OptimizationOptions opt_;
    int num_threads_;
};

}  // namespace drl
