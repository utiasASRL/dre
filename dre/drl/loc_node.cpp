#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <omp.h>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/wait_for_message.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <std_msgs/msg/string.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include "dre/msg/drl_estimate.hpp"
#include "dre/msg/local_map_info.hpp"
#include "dre/msg/radar_info.hpp"

#include <ba/map/voxel_map.hpp>
#include <ba/scans/local_map_scan.hpp>
#include <ba/utils/ba_config.hpp>
#include <lgmath/se2/Transformation.hpp>
#include <lgmath/so2/Rotation.hpp>

namespace fs = std::filesystem;

// Localizes each DRO local map against a voxel map by direct intensity alignment.
// /initialpose is the map pose of DRO's odometry origin: the first frame starts from it
// composed with DRO's pose, later frames from the previous estimate moved by DRO's
// relative motion.
class LocNode : public rclcpp::Node {
public:
    LocNode() : Node("loc_node") {
        load_config();
        cv::setNumThreads(num_threads_);

        voxel_map_.load_from_file(map_path_);
        RCLCPP_INFO(get_logger(), "Voxel map loaded: %zu voxels, built from '%s'",
                    voxel_map_.size(), voxel_map_.sequence_id().c_str());

        estimate_pub_ = create_publisher<dre::msg::DRLEstimate>("/drl_estimate", 10);

        rclcpp::QoS latched(1);
        latched.transient_local();
        map_path_pub_ = create_publisher<std_msgs::msg::String>("/map_path", latched);
        std_msgs::msg::String map_path_msg;
        map_path_msg.data = map_path_;
        map_path_pub_->publish(map_path_msg);

        rclcpp::QoS pose_qos(10);
        pose_qos.transient_local();
        initial_pose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
            "/initialpose", pose_qos,
            std::bind(&LocNode::initial_pose_callback, this, std::placeholders::_1));

        open_outputs();

        image_sub_.subscribe(this, "/dro_local_map_image");
        info_sub_.subscribe(this, "/dro_local_map_info");
        if (opt_opts_.use_cumul_thresh) {
            cumul_sub_.subscribe(this, "/dro_cumulated_returns_image");
            sync_cumul_ = std::make_shared<SyncCumul>(SyncCumulPolicy(10), image_sub_, cumul_sub_, info_sub_);
            sync_cumul_->registerCallback(std::bind(&LocNode::process, this, std::placeholders::_1,
                                                    std::placeholders::_2, std::placeholders::_3));
        } else {
            sync_ = std::make_shared<Sync>(SyncPolicy(10), image_sub_, info_sub_);
            sync_->registerCallback(std::bind(&LocNode::process_no_cumul, this, std::placeholders::_1,
                                              std::placeholders::_2));
        }
        RCLCPP_INFO(get_logger(), "Waiting for initial pose on /initialpose...");
    }

private:
    using ImageMsg = sensor_msgs::msg::Image;
    using InfoMsg = dre::msg::LocalMapInfo;
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<ImageMsg, InfoMsg>;
    using Sync = message_filters::Synchronizer<SyncPolicy>;
    using SyncCumulPolicy = message_filters::sync_policies::ApproximateTime<ImageMsg, ImageMsg, InfoMsg>;
    using SyncCumul = message_filters::Synchronizer<SyncCumulPolicy>;

    static lgmath::se2::Transformation make_pose(double x, double y, double theta) {
        lgmath::so2::Rotation C(theta);
        Eigen::Vector2d r(x, y);
        return lgmath::se2::Transformation(C.matrix(), -C.matrix().transpose() * r);
    }

    static int64_t stamp_to_us(const builtin_interfaces::msg::Time& stamp) {
        return static_cast<int64_t>(stamp.sec) * 1000000LL + static_cast<int64_t>(stamp.nanosec) / 1000LL;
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
        stats_out_ << "t_us,iterations,cost,num_voxels,std_x,std_y,std_theta,runtime_ms\n";
        std::ofstream(dir / "map_info.txt") << "map_path " << map_path_ << "\n"
                                            << "map_sequence_id " << voxel_map_.sequence_id() << "\n";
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
        RCLCPP_INFO(get_logger(), "Received initial pose: x=%.2f, y=%.2f, yaw=%.2f",
                    msg->pose.pose.position.x, msg->pose.pose.position.y, yaw);
    }

    void process_no_cumul(const ImageMsg::ConstSharedPtr& img_msg, const InfoMsg::ConstSharedPtr& info_msg) {
        process(img_msg, nullptr, info_msg);
    }

    void process(const ImageMsg::ConstSharedPtr& img_msg, const ImageMsg::ConstSharedPtr& cumul_msg,
                 const InfoMsg::ConstSharedPtr& info_msg) {
        if (!has_initial_pose_) {
            return;
        }
        const auto t_start = std::chrono::steady_clock::now();
        const int64_t t_us = stamp_to_us(info_msg->header.stamp);

        // Wider blur for the first frames, while the initial pose may be far off
        ba::FrameProcessingOptions proc = proc_opts_;
        if (frame_count_ < static_cast<uint64_t>(init_blur_frames_)) {
            proc.adaptive_blur = false;
            proc.gauss_blur_sigma *= init_blur_scale_;
        }
        const cv::Mat local_map = ba::LocalMapScan::blur(to_mat(*img_msg), proc);
        const cv::Mat cumul = cumul_msg ? to_mat(*cumul_msg) : cv::Mat();

        const lgmath::se2::Transformation dro_pose = make_pose(info_msg->x, info_msg->y, info_msg->theta);
        const lgmath::se2::Transformation init_pose =
            has_prev_ ? prev_loc_pose_ * (prev_dro_pose_.inverse() * dro_pose) : initial_pose_ * dro_pose;

        ba::LocalMapScan scan(t_us, static_cast<int>(frame_count_), info_msg->resolution, proc_opts_.max_dist,
                              opt_opts_, init_pose.toSE3(), local_map, cumul);

        // Voxels are fetched once: the pose moves little during the solve
        const auto voxel_keys = voxel_map_.get_voxels_in_range(init_pose, proc_opts_.max_dist);

        Eigen::Matrix3d lhs = Eigen::Matrix3d::Zero();
        double cost = 0.0;
        double prev_cost = 0.0;
        int num_voxels = 0;
        int iterations = 0;
        for (int iter = 0; iter < opt_opts_.max_iterations; ++iter) {
            Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
            lhs.setZero();
            cost = 0.0;
            num_voxels = 0;

#pragma omp parallel num_threads(num_threads_)
            {
                Eigen::Matrix3d lhs_local = Eigen::Matrix3d::Zero();
                Eigen::Vector3d rhs_local = Eigen::Vector3d::Zero();
                double cost_local = 0.0;
                int count_local = 0;

#pragma omp for schedule(static)
                for (size_t i = 0; i < voxel_keys.size(); ++i) {
                    const auto& idx = voxel_keys[i];
                    const double vx = static_cast<double>(idx.first) * voxel_map_.res();
                    const double vy = static_cast<double>(idx.second) * voxel_map_.res();
                    const auto meas = scan.interpolate(vx, vy);
                    if (!meas.has_value()) {
                        continue;
                    }
                    const double w_sqrt = std::sqrt(1.0 / meas->covariance);
                    const double err = (voxel_map_.at(idx) - meas->intensity) * w_sqrt;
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

            if (num_voxels == 0) {
                break;
            }
            Eigen::LDLT<Eigen::Matrix3d> ldlt(lhs);
            if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
                break;
            }
            const Eigen::Vector3d delta = -opt_opts_.alpha * ldlt.solve(rhs);
            scan.update_pose(delta);
            iterations = iter + 1;

            if (iter != 0 && (delta.norm() < opt_opts_.convergence_tol ||
                              std::abs(prev_cost - cost) < opt_opts_.convergence_tol)) {
                break;
            }
            prev_cost = cost;
        }

        if (num_voxels == 0) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                                 "No map voxels overlap the scan at t=%ld; keeping the odometry prediction.", t_us);
        }

        const lgmath::se2::Transformation pose = scan.pose2d();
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

        const double runtime_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        if (traj_out_.is_open()) {
            traj_out_ << t_us << " " << std::setprecision(10) << x << " " << y << " " << theta << "\n";
            traj_out_.flush();
            stats_out_ << t_us << "," << iterations << "," << std::setprecision(8) << cost << "," << num_voxels << ","
                       << std_dev(0) << "," << std_dev(1) << "," << std_dev(2) << "," << runtime_ms << "\n";
            stats_out_.flush();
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
    message_filters::Subscriber<ImageMsg> image_sub_;
    message_filters::Subscriber<ImageMsg> cumul_sub_;
    message_filters::Subscriber<InfoMsg> info_sub_;
    std::shared_ptr<Sync> sync_;
    std::shared_ptr<SyncCumul> sync_cumul_;
    ba::VoxelMap voxel_map_{1.0};

    bool has_initial_pose_ = false;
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
