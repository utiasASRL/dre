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
#include <message_filters/sync_policies/exact_time.h>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include "dre/msg/drl_estimate.hpp"
#include "dre/msg/local_map_info.hpp"
#include "dre/msg/radar_info.hpp"

#include "drl_core.hpp"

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
        localizer_ = std::make_unique<drl::Localizer>(voxel_map_, proc_opts_, opt_opts_, num_threads_, speed_opts_);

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

        // Best effort drops a frame on a lost fragment instead of stalling later frames until it is resent
        const rmw_qos_profile_t image_qos = best_effort_images_ ? rmw_qos_profile_sensor_data : rmw_qos_profile_default;
        image_sub_.subscribe(this, "/dro_local_map_image", image_qos);
        info_sub_.subscribe(this, "/dro_local_map_info");
        if (opt_opts_.use_cumul_thresh) {
            cumul_sub_.subscribe(this, "/dro_cumulated_returns_image", image_qos);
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
        num_threads_ = config["num_threads"].as<int>();
        if (config["init_blur"]) {
            init_blur_frames_ = config["init_blur"]["frames"].as<int>(init_blur_frames_);
            init_blur_scale_ = config["init_blur"]["scale"].as<double>(init_blur_scale_);
        }
        proc_opts_ = ba::load_frame_processing_options(config["frame_processing"]);
        opt_opts_ = ba::load_optimization_options(config["optimization"]);
        speed_opts_ = drl::SpeedOptions::load(config["speed"]);
        if (config["best_effort_images"]) best_effort_images_ = config["best_effort_images"].as<bool>();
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
        stats_out_ << "t_us,iterations,cost,num_voxels,std_x,std_y,std_theta,runtime_ms,blur_ms,scan_ms,voxels_ms,solve_ms,"
                      "cb_start_ns,pub_ns\n";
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
        const int64_t cb_start_ns = wall_ns();
        const auto t_start = std::chrono::steady_clock::now();
        const int64_t t_us = stamp_to_us(info_msg->header.stamp);

        const cv::Mat cumul = cumul_msg ? to_mat(*cumul_msg) : cv::Mat();
        const lgmath::se2::Transformation dro_pose = make_pose(info_msg->x, info_msg->y, info_msg->theta);
        const lgmath::se2::Transformation init_pose =
            has_prev_ ? prev_loc_pose_ * (prev_dro_pose_.inverse() * dro_pose) : initial_pose_ * dro_pose;

        // Wider blur for the first frames, while the initial pose may be far off
        const double blur_scale = frame_count_ < static_cast<uint64_t>(init_blur_frames_) ? init_blur_scale_ : 1.0;
        const drl::Result res = localizer_->localize(to_mat(*img_msg), cumul, info_msg->resolution, init_pose, t_us,
                                                     static_cast<int>(frame_count_), blur_scale);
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
                       << res.times.scan << "," << res.times.voxels << "," << res.times.solve << "," << cb_start_ns << ","
                       << pub_ns << "\n";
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
    rclcpp::Subscription<dre::msg::RadarInfo>::SharedPtr radar_info_sub_;
    rclcpp::Subscription<InfoMsg>::SharedPtr dro_info_sub_;
    std::ofstream pub_times_out_;
    message_filters::Subscriber<ImageMsg> image_sub_;
    message_filters::Subscriber<ImageMsg> cumul_sub_;
    message_filters::Subscriber<InfoMsg> info_sub_;
    std::shared_ptr<Sync> sync_;
    std::shared_ptr<SyncCumul> sync_cumul_;
    ba::VoxelMap voxel_map_{1.0};
    std::unique_ptr<drl::Localizer> localizer_;
    drl::SpeedOptions speed_opts_;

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
    bool best_effort_images_ = false;
    ba::FrameProcessingOptions proc_opts_;
    ba::OptimizationOptions opt_opts_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<LocNode>());
    rclcpp::shutdown();
    return 0;
}
