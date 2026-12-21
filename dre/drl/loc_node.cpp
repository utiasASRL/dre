#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <vector>
#include <omp.h>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/wait_for_message.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <std_msgs/msg/string.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/exact_time.h>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include "dre/msg/drl_estimate.hpp"
#include "dre/msg/local_map_info.hpp"
#include "dre/msg/radar_info.hpp"
#include "drtr_submaps.hpp"

#include <ba/map/voxel_map.hpp>
#include <ba/scans/local_map_scan.hpp>
#include <ba/utils/ba_config.hpp>
#include <lgmath/se2/Transformation.hpp>
#include <lgmath/so2/Rotation.hpp>

namespace fs = std::filesystem;

// Per-frame direct radar localization against a voxel map
namespace drl {

// Wall time of each stage of one frame, in ms
struct StageTimes {
    double blur = 0.0;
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
    // map: the voxel map, or nullptr when the voxels are given with each frame
    Localizer(const ba::VoxelMap* map, const ba::FrameProcessingOptions& proc, const ba::OptimizationOptions& opt,
              int num_threads)
        : map_(map), proc_(proc), opt_(opt), num_threads_(num_threads) {
        if (map_) build_voxel_index();
    }

    // Aligns a raw 8-bit DRO local map (and optional cumulative returns) to the map, starting from init_pose.
    // blur_scale widens the Gaussian blur.
    Result localize(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                    const lgmath::se2::Transformation& init_pose, double blur_scale = 1.0) const {
        // Voxels are fetched once: the pose moves little during the solve
        const auto t0 = Clock::now();
        std::vector<double> vx, vy, vi;
        voxels_in_range(init_pose, vx, vy, vi);
        const double voxels_ms = ms(t0, Clock::now());
        Result out = localize(img_u8, cumul_u8, res, init_pose, vx, vy, vi, blur_scale);
        out.times.voxels = voxels_ms;
        out.times.total += voxels_ms;
        return out;
    }

    // Same, against the given map voxels (centres vx, vy and intensities vi in the map frame)
    Result localize(const cv::Mat& img_u8, const cv::Mat& cumul_u8, double res,
                    const lgmath::se2::Transformation& init_pose, const std::vector<double>& vx,
                    const std::vector<double>& vy, const std::vector<double>& vi, double blur_scale = 1.0) const {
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
            local_map = blur_bands(img_u8, win, proc_.gauss_blur_sigma * blur_scale);
        }
        const cv::Mat cumul = cumul_u8.empty() ? cv::Mat() : cumul_u8(win);
        const auto t1 = Clock::now();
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
        out.times.solve = ms(t2, t3);
        out.times.total = ms(t0, t3);
        return out;
    }

private:
    using Clock = std::chrono::steady_clock;

    static double ms(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    // Pixels dropped on each side of a dimension
    int crop_margin(int size, double res) const {
        const double half = std::ceil(proc_.max_dist / res) + 2.0;
        const double margin = std::floor(0.5 * (size - 1) - half);
        return (std::isfinite(margin) && margin > 0.0) ? static_cast<int>(margin) : 0;
    }

    // Gaussian blur in row bands blurred in parallel, each with kernel-radius halo rows so the result equals a
    // whole-image blur; normalized to [0, 1] over the image, with the window returned in 8 bits
    cv::Mat blur_bands(const cv::Mat& img_u8, const cv::Rect& win, double sigma) const {
        const cv::Rect region(0, 0, img_u8.cols, img_u8.rows);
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
        const auto keys = map_->get_sorted_keys();
        vox_y_.resize(keys.size());
        vox_val_.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i == 0 || keys[i].first != keys[i - 1].first) {
                col_x_.push_back(keys[i].first);
                col_start_.push_back(i);
            }
            vox_y_[i] = keys[i].second;
            vox_val_[i] = map_->at(keys[i]);
        }
        col_start_.push_back(keys.size());
    }

    // Voxels within max_dist of the pose, in (x, y) order
    void voxels_in_range(const lgmath::se2::Transformation& pose, std::vector<double>& vx, std::vector<double>& vy,
                         std::vector<double>& vi) const {
        const double res = map_->res();
        const double max_dist = proc_.max_dist;
        const Eigen::Matrix3d pose_mat = pose.matrix();
        const auto center = map_->index(pose_mat(0, 2), pose_mat(1, 2));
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

    const ba::VoxelMap* map_;
    ba::FrameProcessingOptions proc_;
    ba::OptimizationOptions opt_;
    int num_threads_;
    std::vector<int32_t> col_x_;     // voxel index: distinct x, ascending
    std::vector<size_t> col_start_;  // first voxel of each column, plus the end
    std::vector<int32_t> vox_y_;     // y of every voxel, sorted within its column
    std::vector<double> vox_val_;
    mutable cv::Mat blurred_;        // blur buffer, kept between frames
};

}  // namespace drl

// Localizes each DRO local map against a voxel map by direct intensity alignment.
// /initialpose is the map pose of DRO's odometry origin: the first frame starts from it
// composed with DRO's pose, later frames from the previous estimate moved by DRO's
// relative motion. With map_type submaps (DRTR), the map is a teach run's submap table
// (map_path: its drtr/ folder) and each frame is aligned to the submap of the teach vertex
// closest to its predicted pose.
class LocNode : public rclcpp::Node {
public:
    LocNode() : Node("loc_node") {
        load_config();
        cv::setNumThreads(num_threads_);

        if (submaps_) {
            submap_store_ = std::make_unique<drtr::SubmapStore>(map_path_, submap_opts_);
            map_sequence_id_ = fs::absolute(fs::path(map_path_)).lexically_normal().parent_path().filename().string();
            RCLCPP_INFO(get_logger(), "Submap table loaded: %zu vertices, %zu submaps, from '%s'",
                        submap_store_->vertices().size(), submap_store_->submaps().size(), map_sequence_id_.c_str());
            localizer_ = std::make_unique<drl::Localizer>(nullptr, proc_opts_, opt_opts_, num_threads_);
        } else {
            voxel_map_.load_from_file(map_path_);
            map_sequence_id_ = voxel_map_.sequence_id();
            RCLCPP_INFO(get_logger(), "Voxel map loaded: %zu voxels, built from '%s'",
                        voxel_map_.size(), voxel_map_.sequence_id().c_str());
            localizer_ = std::make_unique<drl::Localizer>(&voxel_map_, proc_opts_, opt_opts_, num_threads_);
        }

        estimate_pub_ = create_publisher<dre::msg::DRLEstimate>("/drl_estimate", 10);

        rclcpp::QoS latched(1);
        latched.transient_local();
        map_path_pub_ = create_publisher<std_msgs::msg::String>("/map_path", latched);
        std_msgs::msg::String map_path_msg;
        map_path_msg.data = map_path_;
        map_path_pub_->publish(map_path_msg);

        rclcpp::QoS pose_qos(10);
        pose_qos.transient_local();
        // Publish times (source timestamps) of the radar scans and DRO outputs, for end-to-end latency
        radar_info_sub_ = create_subscription<dre::msg::RadarInfo>(
            "/dre/radar/info", rclcpp::SensorDataQoS().keep_last(50),
            [this](const dre::msg::RadarInfo::SharedPtr msg, const rclcpp::MessageInfo& info) {
                if (pub_times_out_.is_open()) {
                    pub_times_out_ << "radar," << stamp_to_us(msg->header.stamp) << ","
                                   << info.get_rmw_message_info().source_timestamp << "," << wall_ns() << "\n";
                }
            });
        dro_info_sub_ = create_subscription<InfoMsg>(
            "/dro_local_map_info", 50, [this](const InfoMsg::SharedPtr msg, const rclcpp::MessageInfo& info) {
                if (pub_times_out_.is_open()) {
                    pub_times_out_ << "dro," << stamp_to_us(msg->header.stamp) << ","
                                   << info.get_rmw_message_info().source_timestamp << "," << wall_ns() << "\n";
                }
            });

        initial_pose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
            "/initialpose", pose_qos,
            std::bind(&LocNode::initial_pose_callback, this, std::placeholders::_1));

        open_outputs();

        // Deep enough to hold the frames that arrive while the ones received before the
        // initial pose are localized
        rmw_qos_profile_t frame_qos = rmw_qos_profile_default;
        frame_qos.depth = kFrameQueue;
        image_sub_.subscribe(this, "/dro_local_map_image", frame_qos);
        info_sub_.subscribe(this, "/dro_local_map_info", frame_qos);
        if (opt_opts_.use_cumul_thresh) {
            cumul_sub_.subscribe(this, "/dro_cumulated_returns_image", frame_qos);
            sync_cumul_ = std::make_shared<SyncCumul>(SyncCumulPolicy(kFrameQueue), image_sub_, cumul_sub_, info_sub_);
            sync_cumul_->registerCallback(std::bind(&LocNode::process, this, std::placeholders::_1,
                                                    std::placeholders::_2, std::placeholders::_3));
        } else {
            sync_ = std::make_shared<Sync>(SyncPolicy(kFrameQueue), image_sub_, info_sub_);
            sync_->registerCallback(std::bind(&LocNode::process_no_cumul, this, std::placeholders::_1,
                                              std::placeholders::_2));
        }
        RCLCPP_INFO(get_logger(), "Waiting for initial pose on /initialpose...");
    }

private:
    using ImageMsg = sensor_msgs::msg::Image;
    using InfoMsg = dre::msg::LocalMapInfo;
    using SyncPolicy = message_filters::sync_policies::ExactTime<ImageMsg, InfoMsg>;
    using Sync = message_filters::Synchronizer<SyncPolicy>;
    using SyncCumulPolicy = message_filters::sync_policies::ExactTime<ImageMsg, ImageMsg, InfoMsg>;
    using SyncCumul = message_filters::Synchronizer<SyncCumulPolicy>;

    static lgmath::se2::Transformation make_pose(double x, double y, double theta) {
        lgmath::so2::Rotation C(theta);
        Eigen::Vector2d r(x, y);
        return lgmath::se2::Transformation(C.matrix(), -C.matrix().transpose() * r);
    }

    static int64_t stamp_to_us(const builtin_interfaces::msg::Time& stamp) {
        return static_cast<int64_t>(stamp.sec) * 1000000LL + static_cast<int64_t>(stamp.nanosec) / 1000LL;
    }

    static int64_t wall_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static cv::Mat to_mat(const ImageMsg& msg) {
        return cv::Mat(msg.height, msg.width, CV_8UC1, const_cast<uint8_t*>(msg.data.data()), msg.step);
    }

    void load_config() {
        declare_parameter<std::string>("config_file", "");
        declare_parameter<std::string>("output_path", "");
        const std::string config_file = get_parameter("config_file").as_string();
        if (config_file.empty()) {
            throw std::runtime_error("Config file path must be provided as a parameter 'config_file'.");
        }
        output_root_ = get_parameter("output_path").as_string();

        YAML::Node config = YAML::LoadFile(config_file);
        map_path_ = config["map_path"].as<std::string>();
        const std::string map_type = config["map_type"].as<std::string>("voxel_map");
        if (map_type == "submaps") {
            submaps_ = true;
            if (const YAML::Node sub = config["submaps"]) {
                submap_opts_.map_resolution = sub["map_resolution"].as<double>(submap_opts_.map_resolution);
                submap_opts_.blur_sigma = sub["blur_sigma"].as<double>(submap_opts_.blur_sigma);
                submap_opts_.local_map_res = sub["local_map_res"].as<double>(submap_opts_.local_map_res);
                submap_opts_.search_depth = sub["search_depth"].as<int>(submap_opts_.search_depth);
                submap_opts_.search_back_depth = sub["search_back_depth"].as<int>(submap_opts_.search_back_depth);
                submap_opts_.angle_weight = sub["angle_weight"].as<double>(submap_opts_.angle_weight);
                submap_opts_.cache_size = sub["cache_size"].as<size_t>(submap_opts_.cache_size);
            }
        } else if (map_type != "voxel_map") {
            throw std::runtime_error("Unknown map_type '" + map_type + "' (voxel_map or submaps)");
        }
        num_threads_ = config["num_threads"].as<int>();
        if (config["init_blur"]) {
            init_blur_frames_ = config["init_blur"]["frames"].as<int>(init_blur_frames_);
            init_blur_scale_ = config["init_blur"]["scale"].as<double>(init_blur_scale_);
        }
        proc_opts_ = ba::load_frame_processing_options(config["frame_processing"]);
        opt_opts_ = ba::load_optimization_options(config["optimization"]);
        if (!opt_opts_.use_cumul_thresh) {
            opt_opts_.cumul_thresh = std::numeric_limits<double>::infinity();
            opt_opts_.zero_thresh = std::numeric_limits<double>::infinity();
        }
    }

    // Results go to <output_path>/<sequence_id>/, the sequence learned from one RadarInfo message
    void open_outputs() {
        if (output_root_.empty()) {
            RCLCPP_WARN(get_logger(), "No output_path given, localization results are not saved.");
            return;
        }
        RCLCPP_INFO(get_logger(), "Waiting for a radar info message to learn the sequence ID...");
        dre::msg::RadarInfo radar_info;
        auto self = std::shared_ptr<rclcpp::Node>(this, [](rclcpp::Node*) {});
        if (!rclcpp::wait_for_message(radar_info, self, "/dre/radar/info")) {
            throw std::runtime_error("Timed out waiting for a radar info message.");
        }
        const fs::path dir = fs::path(output_root_) / radar_info.sequence_id;
        fs::create_directories(dir);
        traj_out_.open(dir / "drl_traj.txt");
        stats_out_.open(dir / "drl_stats.csv");
        pub_times_out_.open(dir / "pub_times.csv");
        pub_times_out_ << "topic,t_us,pub_ns,take_ns\n";
        stats_out_ << "t_us,iterations,cost,num_voxels,std_x,std_y,std_theta,runtime_ms,blur_ms,voxels_ms,solve_ms,"
                      "cb_start_ns,pub_ns\n";
        if (submaps_) {
            drtr_out_.open(dir / "drtr_loc.txt");
        }
        std::ofstream(dir / "map_info.txt") << "map_path " << map_path_ << "\n"
                                            << "map_sequence_id " << map_sequence_id_ << "\n";
        RCLCPP_INFO(get_logger(), "Saving localization results to %s", dir.c_str());
    }

    void initial_pose_callback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg) {
        if (has_initial_pose_) {
            return;
        }
        const auto& q = msg->pose.pose.orientation;
        const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        initial_pose_ = make_pose(msg->pose.pose.position.x, msg->pose.pose.position.y, yaw);
        has_initial_pose_ = true;
        RCLCPP_INFO(get_logger(), "Received initial pose: x=%.2f, y=%.2f, yaw=%.2f; localizing %zu earlier frames",
                    msg->pose.pose.position.x, msg->pose.pose.position.y, yaw, pending_.size());
        while (!pending_.empty()) {
            const Frame f = pending_.front();
            pending_.pop_front();
            process(f.img, f.cumul, f.info);
        }
    }

    void process_no_cumul(const ImageMsg::ConstSharedPtr& img_msg, const InfoMsg::ConstSharedPtr& info_msg) {
        process(img_msg, nullptr, info_msg);
    }

    void process(const ImageMsg::ConstSharedPtr& img_msg, const ImageMsg::ConstSharedPtr& cumul_msg,
                 const InfoMsg::ConstSharedPtr& info_msg) {
        if (!has_initial_pose_) {
            // Kept until the initial pose arrives, then localized in order
            pending_.push_back({img_msg, cumul_msg, info_msg});
            if (pending_.size() > kMaxPending) {
                pending_.pop_front();
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                                     "No initial pose yet; dropping the oldest frames received before it.");
            }
            return;
        }
        const int64_t cb_start_ns = wall_ns();
        const auto t_start = std::chrono::steady_clock::now();
        const int64_t t_us = stamp_to_us(info_msg->header.stamp);

        const cv::Mat cumul = cumul_msg ? to_mat(*cumul_msg) : cv::Mat();
        const lgmath::se2::Transformation dro_pose = make_pose(info_msg->x, info_msg->y, info_msg->theta);
        const lgmath::se2::Transformation init_pose =
            has_prev_ ? prev_loc_pose_ * (prev_dro_pose_.inverse() * dro_pose) : initial_pose_ * dro_pose;

        // Wider blur for the first frames, while the initial pose may be far off
        const double blur_scale = frame_count_ < static_cast<uint64_t>(init_blur_frames_) ? init_blur_scale_ : 1.0;
        drl::Result res;
        size_t trunk = 0;
        if (submaps_) {
            // Submap of the trunk vertex, in the map frame
            const auto vox_t0 = std::chrono::steady_clock::now();
            trunk = submap_store_->update_trunk(init_pose);
            const int submap_id = submap_store_->vertices()[trunk].submap;
            const auto vox = submap_store_->voxels(submap_id);
            const Eigen::Matrix3d T = submap_store_->submaps()[submap_id].pose.matrix();
            const size_t n = vox->x.size();
            std::vector<double> vx(n), vy(n);
            for (size_t k = 0; k < n; ++k) {
                vx[k] = T(0, 0) * vox->x[k] + T(0, 1) * vox->y[k] + T(0, 2);
                vy[k] = T(1, 0) * vox->x[k] + T(1, 1) * vox->y[k] + T(1, 2);
            }
            const double voxels_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vox_t0).count();
            res = localizer_->localize(to_mat(*img_msg), cumul, info_msg->resolution, init_pose, vx, vy, vox->i,
                                       blur_scale);
            res.times.voxels = voxels_ms;
            res.times.total += voxels_ms;
        } else {
            res = localizer_->localize(to_mat(*img_msg), cumul, info_msg->resolution, init_pose, blur_scale);
        }
        const int num_voxels = res.num_voxels;
        const int iterations = res.iterations;
        const double cost = res.cost;
        const Eigen::Matrix3d& lhs = res.lhs;

        if (num_voxels == 0) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                                 "No map voxels overlap the scan at t=%ld; keeping the odometry prediction.", t_us);
        }

        const lgmath::se2::Transformation pose = res.pose;
        prev_loc_pose_ = pose;
        prev_dro_pose_ = dro_pose;
        has_prev_ = true;

        Eigen::Vector3d std_dev = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
        if (num_voxels > 0 && lhs.determinant() > 0.0) {
            std_dev = lhs.inverse().diagonal().cwiseSqrt();
        }
        const double x = pose.r_ab_inb()(0);
        const double y = pose.r_ab_inb()(1);
        const double theta = pose.vec()(2);

        auto estimate = std::make_unique<dre::msg::DRLEstimate>();
        estimate->header = img_msg->header;
        estimate->x = x;
        estimate->y = y;
        estimate->theta = theta;
        estimate->iterations = iterations;
        estimate->cost = cost;
        estimate_pub_->publish(std::move(estimate));
        const int64_t pub_ns = wall_ns();


        const double runtime_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        if (traj_out_.is_open()) {
            traj_out_ << t_us << " " << std::setprecision(10) << x << " " << y << " " << theta << "\n";
            traj_out_.flush();
            stats_out_ << t_us << "," << iterations << "," << std::setprecision(8) << cost << "," << num_voxels << ","
                       << std_dev(0) << "," << std_dev(1) << "," << std_dev(2) << "," << runtime_ms << "," << res.times.blur << ","
                       << res.times.voxels << "," << res.times.solve << "," << cb_start_ns << ","
                       << pub_ns << "\n";
            stats_out_.flush();
        }
        if (drtr_out_.is_open()) {
            // Pose of the scan in the frame of the trunk vertex
            const auto& vertex = submap_store_->vertices()[trunk];
            const lgmath::se2::Transformation T_vertex_scan = vertex.pose.inverse() * pose;
            drtr_out_ << t_us << " " << vertex.t_us << " " << std::setprecision(10) << T_vertex_scan.r_ab_inb()(0)
                      << " " << T_vertex_scan.r_ab_inb()(1) << " " << T_vertex_scan.vec()(2) << "\n";
            drtr_out_.flush();
        }

        if (frame_count_ == 0) {
            stats_start_ = std::chrono::steady_clock::now();
        }
        ++frame_count_;
        sum_runtime_ms_ += runtime_ms;
        if (frame_count_ % 50 == 0) {
            const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - stats_start_).count();
            RCLCPP_INFO(get_logger(), "Frames processed: %lu | avg FPS: %.2f | avg runtime/frame: %.1f ms",
                        static_cast<unsigned long>(frame_count_),
                        elapsed_s > 0.0 ? static_cast<double>(frame_count_) / elapsed_s : 0.0,
                        sum_runtime_ms_ / static_cast<double>(frame_count_));
        }
    }

    rclcpp::Publisher<dre::msg::DRLEstimate>::SharedPtr estimate_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr map_path_pub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initial_pose_sub_;
    rclcpp::Subscription<dre::msg::RadarInfo>::SharedPtr radar_info_sub_;
    rclcpp::Subscription<InfoMsg>::SharedPtr dro_info_sub_;
    std::ofstream pub_times_out_;
    message_filters::Subscriber<ImageMsg> image_sub_;
    message_filters::Subscriber<ImageMsg> cumul_sub_;
    message_filters::Subscriber<InfoMsg> info_sub_;
    std::shared_ptr<Sync> sync_;
    std::shared_ptr<SyncCumul> sync_cumul_;
    ba::VoxelMap voxel_map_{1.0};
    bool submaps_ = false;
    drtr::SubmapOptions submap_opts_;
    std::unique_ptr<drtr::SubmapStore> submap_store_;
    std::string map_sequence_id_;
    std::ofstream drtr_out_;
    std::unique_ptr<drl::Localizer> localizer_;

    bool has_initial_pose_ = false;
    // Frames received before the initial pose
    struct Frame {
        ImageMsg::ConstSharedPtr img, cumul;
        InfoMsg::ConstSharedPtr info;
    };
    static constexpr size_t kMaxPending = 400;
    static constexpr size_t kFrameQueue = 100;
    std::deque<Frame> pending_;
    lgmath::se2::Transformation initial_pose_;
    bool has_prev_ = false;
    lgmath::se2::Transformation prev_loc_pose_;
    lgmath::se2::Transformation prev_dro_pose_;

    std::ofstream traj_out_;
    std::ofstream stats_out_;

    uint64_t frame_count_ = 0;
    double sum_runtime_ms_ = 0.0;
    std::chrono::steady_clock::time_point stats_start_;

    std::string map_path_;
    std::string output_root_;
    int num_threads_ = 1;
    int init_blur_frames_ = 80;
    double init_blur_scale_ = 3.0;
    ba::FrameProcessingOptions proc_opts_;
    ba::OptimizationOptions opt_opts_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<LocNode>());
    rclcpp::shutdown();
    return 0;
}
